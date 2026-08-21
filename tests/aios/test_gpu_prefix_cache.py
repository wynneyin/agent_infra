from __future__ import annotations

import importlib.util
import os

import pytest
import torch


MODEL_PATH = os.environ.get("AGENT_INFRA_TEST_MODEL")
GPU_REASON = "requires CUDA, flashinfer, and AGENT_INFRA_TEST_MODEL for a local model"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("flashinfer") is None
    or not MODEL_PATH,
    reason=GPU_REASON,
)


@pytest.fixture(scope="module")
def llm():
    from aios import LLM

    assert MODEL_PATH is not None
    model = LLM(
        MODEL_PATH,
        enable_agent_prefix_cache=True,
        agent_cache_policy="lru",
        enable_cuda_graph=os.environ.get("AGENT_INFRA_TEST_CUDA_GRAPH") == "1",
        max_running_reqs=1,
    )
    yield model
    model.close()


def _prompt(
    token_ids: tuple[int, ...],
    shared_end: int,
    *,
    agent_id: str,
    session_id: str,
    private_tail: bool = False,
):
    from agent_infra import (
        AgentMetadata,
        AgentPrompt,
        ContextSpan,
        ContextType,
        SharingScope,
    )

    tail_scope = SharingScope.PRIVATE if private_tail else SharingScope.SESSION
    tail_domain = "private" if private_tail else f"session:{session_id}"
    return AgentPrompt(
        token_ids=token_ids,
        spans=(
            ContextSpan(
                0,
                shared_end,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "gpu-system:v1",
            ),
            ContextSpan(
                shared_end,
                len(token_ids),
                ContextType.USER,
                tail_scope,
                tail_domain,
            ),
        ),
        metadata=AgentMetadata(agent_id, session_id, 0, "act"),
    )


def _generate(llm, prompt, max_tokens: int = 4):
    from aios import SamplingParams

    return llm.generate(
        [prompt],
        SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True),
        max_running_reqs=1,
    )[0]["token_ids"]


def _metric_delta(before, after, name: str):
    return int(after[name]) - int(before[name])


def test_gpu_greedy_output_is_identical_with_lru_and_agent_aware_cache(llm) -> None:
    text = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with one short word."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    token_ids = tuple(llm.tokenizer.encode(text))
    prompt = _prompt(
        token_ids,
        len(token_ids) - 1,
        agent_id="gpu-agent",
        session_id="gpu-session",
    )

    baseline = _generate(llm, list(token_ids))
    outputs = []
    for policy in ("lru", "agent_aware"):
        llm.set_prefix_cache_policy(policy)
        first = _generate(llm, prompt)
        before = llm.prefix_cache_metrics()
        second = _generate(llm, prompt)
        after = llm.prefix_cache_metrics()
        outputs.extend((first, second))
        assert _metric_delta(before, after, "prefix_cache_hit_tokens") > 0
        assert _metric_delta(before, after, "prefix_cache_miss_tokens") == 1

    assert all(output == baseline for output in outputs)
    llm.cache_manager.check_integrity()


def test_gpu_partial_cross_agent_private_reset_and_policy_switch(llm) -> None:
    common = tuple(
        llm.tokenizer.encode(
            "<system>Inspect code carefully and verify the focused change.</system>\n",
            add_special_tokens=False,
        )
    )
    tail_a = tuple(
        llm.tokenizer.encode(
            "<user>Inspect allocator ownership.</user>", add_special_tokens=False
        )
    )
    tail_b = tuple(
        llm.tokenizer.encode(
            "<user>Inspect scheduler cleanup.</user>", add_special_tokens=False
        )
    )
    first = _prompt(
        common + tail_a,
        len(common),
        agent_id="agent-a",
        session_id="session-a",
    )
    second = _prompt(
        common + tail_b,
        len(common),
        agent_id="agent-b",
        session_id="session-b",
    )
    private = _prompt(
        common + tail_a,
        len(common),
        agent_id="agent-private",
        session_id="session-private",
        private_tail=True,
    )

    llm.set_prefix_cache_policy("lru")
    assert _generate(llm, list(first.token_ids), 1) == _generate(llm, first, 1)
    before = llm.prefix_cache_metrics()
    assert _generate(llm, list(second.token_ids), 1) == _generate(llm, second, 1)
    after = llm.prefix_cache_metrics()
    assert _metric_delta(before, after, "prefix_cache_hit_tokens") == len(common)
    assert _metric_delta(before, after, "prefix_cache_cross_agent_hit_tokens") > 0

    _generate(llm, private, 1)
    middle = llm.prefix_cache_metrics()
    _generate(llm, private, 1)
    after = llm.prefix_cache_metrics()
    assert _metric_delta(middle, after, "prefix_cache_hit_tokens") == len(common)
    assert llm.cache_manager.prefix_index is not None
    assert llm.cache_manager.prefix_index.cacheable_length(private) == len(common)

    llm.reset_prefix_cache()
    before = llm.prefix_cache_metrics()
    _generate(llm, first, 1)
    after = llm.prefix_cache_metrics()
    assert _metric_delta(before, after, "prefix_cache_hit_tokens") == 0

    llm.set_prefix_cache_policy("agent_aware")
    assert llm.agent_cache_policy == "agent_aware"
    assert llm.prefix_cache_state()["prefix_cache_resident_tokens"] == 0
    llm.cache_manager.check_integrity()
