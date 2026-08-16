from __future__ import annotations

import pytest
import torch

from agent_infra import (
    AgentAwareEvictionPolicy,
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    LRUEvictionPolicy,
    SharingScope,
)
from aios.core import SamplingParams
from aios.llm.input import (
    create_cache_policy,
    normalize_generate_inputs,
    normalize_sampling_params,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "hello"}]
        return "rendered:hello"

    def encode(self, text, return_tensors):
        assert text == "rendered:hello"
        assert return_tensors == "pt"
        return torch.tensor([[7, 8, 9]], dtype=torch.int64)


def _agent_prompt() -> AgentPrompt:
    return AgentPrompt(
        token_ids=(10, 11, 12),
        spans=(
            ContextSpan(
                0,
                3,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
        ),
        metadata=AgentMetadata("agent-a", "session-a", 0, "act"),
    )


def test_agent_prompt_becomes_cpu_tensor_and_keeps_contract() -> None:
    prompt = _agent_prompt()

    normalized = normalize_generate_inputs([prompt], FakeTokenizer())

    assert len(normalized.input_ids) == 1
    assert normalized.input_ids[0].is_cpu
    assert normalized.input_ids[0].tolist() == [10, 11, 12]
    assert normalized.agent_prompts == (prompt,)


@pytest.mark.parametrize(
    ("prompts", "expected"),
    [(["hello"], [7, 8, 9]), ([[1, 2, 3]], [1, 2, 3])],
)
def test_ordinary_prompts_do_not_receive_agent_cache_context(prompts, expected) -> None:
    normalized = normalize_generate_inputs(prompts, FakeTokenizer())

    assert normalized.input_ids[0].tolist() == expected
    assert normalized.agent_prompts == (None,)


def test_mixed_prompt_types_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not mix prompt types"):
        normalize_generate_inputs([_agent_prompt(), [1, 2]], FakeTokenizer())


def test_sampling_params_count_must_match_prompt_count() -> None:
    with pytest.raises(ValueError, match="sampling_params count 1 does not match 2 prompts"):
        normalize_sampling_params(2, [SamplingParams()])


def test_cache_policy_factory_validates_name_and_shares_session_tracker() -> None:
    lru, lru_tracker = create_cache_policy("lru", session_tau_seconds=20.0)
    aware, aware_tracker = create_cache_policy(
        "agent_aware", session_tau_seconds=20.0
    )

    assert isinstance(lru, LRUEvictionPolicy)
    assert isinstance(aware, AgentAwareEvictionPolicy)
    assert aware.session_tracker is aware_tracker
    assert lru_tracker.tau_seconds == 20.0
    with pytest.raises(ValueError, match="unknown agent_cache_policy"):
        create_cache_policy("fifo", session_tau_seconds=20.0)
