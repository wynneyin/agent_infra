"""Pinned benchmark sources with size and SHA-256 verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class SourceSpec:
    name: str
    url: str
    revision: str
    filename: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


SWE_AGENT_REVISION = "3ea751c087f32b16e039a2233dd6eefecef325d5"
SWE_AGENT_TRAJECTORY = (
    "trajectories/demonstrations/"
    "replay__marshmallow-code__marshmallow-1867__default__t-0.20__p-0.95__"
    "c-2.00__install-1___install_from_source/"
    "marshmallow-code__marshmallow-1867.traj"
)
SWEBENCH_REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"

SOURCE_SPECS = {
    "swe_agent_trajectory": SourceSpec(
        name="swe_agent_trajectory",
        url=(
            "https://raw.githubusercontent.com/SWE-agent/SWE-agent/"
            f"{SWE_AGENT_REVISION}/{SWE_AGENT_TRAJECTORY}"
        ),
        revision=SWE_AGENT_REVISION,
        filename="marshmallow-code__marshmallow-1867.traj",
        size_bytes=81519,
        sha256="8856076ec31832f20aefa7f0a2714e3ad6bc752f14815d94d2e852e50213a459",
    ),
    "swebench_verified": SourceSpec(
        name="swebench_verified",
        url=(
            "https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/"
            f"resolve/{SWEBENCH_REVISION}/data/test-00000-of-00001.parquet"
        ),
        revision=SWEBENCH_REVISION,
        filename="swebench-verified-test.parquet",
        size_bytes=6304616,
        sha256="030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25",
    ),
}


class SourceVerificationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, spec: SourceSpec) -> dict[str, str | int]:
    if not path.is_file():
        raise SourceVerificationError(f"source file does not exist: {path}")
    actual_size = path.stat().st_size
    if actual_size != spec.size_bytes:
        raise SourceVerificationError(
            f"size mismatch for {spec.name}: expected={spec.size_bytes} "
            f"actual={actual_size} path={path}"
        )
    actual_sha256 = sha256_file(path)
    if actual_sha256 != spec.sha256:
        raise SourceVerificationError(
            f"SHA-256 mismatch for {spec.name}: expected={spec.sha256} "
            f"actual={actual_sha256} path={path}"
        )
    return {
        **spec.to_dict(),
        "path": str(path.resolve()),
        "actual_size_bytes": actual_size,
        "actual_sha256": actual_sha256,
    }


def ensure_source(
    spec: SourceSpec,
    raw_dir: Path,
    *,
    refresh: bool = False,
    timeout_seconds: float = 60.0,
) -> tuple[Path, dict[str, str | int]]:
    """Return a verified cached source, downloading atomically when needed."""

    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / spec.filename
    if destination.exists() and not refresh:
        return destination, verify_file(destination, spec)

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{spec.filename}.", suffix=".tmp", dir=raw_dir, delete=False
        ) as temp:
            temp_path = Path(temp.name)
            request = Request(
                spec.url,
                headers={"User-Agent": "agent-infra-benchmark/1"},
            )
            with urlopen(request, timeout=timeout_seconds) as response:
                while chunk := response.read(1024 * 1024):
                    temp.write(chunk)
            temp.flush()
            os.fsync(temp.fileno())
        verification = verify_file(temp_path, spec)
        temp_path.replace(destination)
        verification = {**verification, "path": str(destination.resolve())}
        return destination, verification
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
