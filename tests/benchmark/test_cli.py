from __future__ import annotations

import pytest

from benchmark.agent_cache import cli


def test_profile_all_expands_to_positive_and_negative_controls() -> None:
    assert cli._profiles("all") == (
        "real",
        "amplified",
        "tool_order_negative",
    )


def test_runtime_validation_refuses_cpu_fallback(monkeypatch) -> None:
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="will not fall back to CPU"):
        cli.validate_runtime("cuda:0")


def test_cli_rejects_duplicate_policies() -> None:
    with pytest.raises(SystemExit):
        cli._parse_args(["--policies", "lru,lru"])
