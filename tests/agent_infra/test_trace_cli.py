from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SMOKE_TRACE = ROOT / "benchmark" / "traces" / "agent_prefix_smoke.jsonl"


def test_trace_cli_emits_stable_json() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent_infra.trace_cli",
            str(SMOKE_TRACE),
            "--json",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "baseline_effective_prefill_tokens": 16,
        "ideal_cross_agent_reuse_tokens": 4,
        "ideal_effective_prefill_tokens": 7,
        "ideal_session_reuse_tokens": 5,
        "query_tokens": 16,
        "request_count": 3,
    }
    assert completed.stdout.endswith("\n")
