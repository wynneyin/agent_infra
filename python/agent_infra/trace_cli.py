"""Command-line entry point for offline Agent trace analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .analysis import analyze_trace
from .trace import read_trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Report theoretical exact-prefix reuse for an Agent trace. "
            "Results are an upper bound, not observed KV cache hits."
        )
    )
    parser.add_argument("trace", type=Path, help="path to a validated trace JSONL")
    parser.add_argument("--json", action="store_true", help="emit stable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = analyze_trace(read_trace(args.trace))
    metrics = result.to_dict()
    if args.json:
        print(json.dumps(metrics, sort_keys=True, separators=(",", ":")))
    else:
        print("Theoretical exact-prefix reuse upper bound")
        for name, value in metrics.items():
            print(f"{name}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
