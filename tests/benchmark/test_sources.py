from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from benchmark.agent_cache.sources import (
    SourceSpec,
    SourceVerificationError,
    ensure_source,
    verify_file,
)


def _spec(path: Path, content: bytes) -> SourceSpec:
    return SourceSpec(
        name="fixture",
        url=path.as_uri(),
        revision="fixture-v1",
        filename="cached.bin",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def test_download_verifies_and_atomically_publishes(tmp_path: Path) -> None:
    content = b"verified benchmark fixture"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    raw = tmp_path / "raw"

    path, provenance = ensure_source(_spec(source, content), raw)

    assert path.read_bytes() == content
    assert provenance["actual_sha256"] == hashlib.sha256(content).hexdigest()
    assert not list(raw.glob("*.tmp"))


def test_invalid_cached_source_is_rejected_without_refresh(tmp_path: Path) -> None:
    content = b"expected"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    raw = tmp_path / "raw"
    raw.mkdir()
    cached = raw / "cached.bin"
    cached.write_bytes(b"damaged")

    with pytest.raises(SourceVerificationError, match="size mismatch"):
        ensure_source(_spec(source, content), raw)
    assert cached.read_bytes() == b"damaged"


def test_refresh_replaces_invalid_cache_only_after_verification(tmp_path: Path) -> None:
    content = b"expected"
    source = tmp_path / "source.bin"
    source.write_bytes(content)
    raw = tmp_path / "raw"
    raw.mkdir()
    cached = raw / "cached.bin"
    cached.write_bytes(b"damaged")

    path, _ = ensure_source(_spec(source, content), raw, refresh=True)

    assert path.read_bytes() == content
    verify_file(path, _spec(source, content))


def test_failed_refresh_preserves_existing_cache(tmp_path: Path) -> None:
    expected = b"expected"
    wrong_source = tmp_path / "source.bin"
    wrong_source.write_bytes(b"wrong")
    raw = tmp_path / "raw"
    raw.mkdir()
    cached = raw / "cached.bin"
    cached.write_bytes(b"existing")

    with pytest.raises(SourceVerificationError):
        ensure_source(_spec(wrong_source, expected), raw, refresh=True)

    assert cached.read_bytes() == b"existing"
