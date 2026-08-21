from __future__ import annotations

import pytest
import torch

from aios.engine.sample import stable_greedy_argmax


def test_stable_greedy_argmax_preserves_clear_maximum() -> None:
    logits = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.bfloat16)

    assert stable_greedy_argmax(logits).tolist() == [1]


def test_stable_greedy_argmax_uses_lowest_id_for_one_ulp_near_tie() -> None:
    left_high = torch.tensor([[19.25, 0.0, 19.375]], dtype=torch.bfloat16)
    right_high = torch.tensor([[19.25, 0.0, 19.125]], dtype=torch.bfloat16)

    assert torch.argmax(left_high, dim=-1).tolist() == [2]
    assert torch.argmax(right_high, dim=-1).tolist() == [0]
    assert stable_greedy_argmax(left_high).tolist() == [0]
    assert stable_greedy_argmax(right_high).tolist() == [0]


def test_stable_greedy_argmax_excludes_values_below_one_ulp_window() -> None:
    logits = torch.tensor([[19.0, 0.0, 19.375]], dtype=torch.bfloat16)

    assert stable_greedy_argmax(logits).tolist() == [2]


def test_stable_greedy_argmax_rejects_integer_logits() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        stable_greedy_argmax(torch.tensor([[1, 2]], dtype=torch.int32))
