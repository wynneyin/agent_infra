from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_cpu_control_modules_import_without_flashinfer() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import aios.core; "
                "import aios.scheduler.cache; "
                "import aios.scheduler.scheduler; "
                "from aios import SamplingParams; "
                "print(SamplingParams.__name__)"
            ),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "SamplingParams"
