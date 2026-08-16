from __future__ import annotations

import importlib.util
import os

import pytest
import torch


MODEL_PATH = os.environ.get("AGENT_INFRA_TEST_MODEL")
GPU_REASON = (
    "requires CUDA, flashinfer, and AGENT_INFRA_TEST_MODEL for a local model"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("flashinfer") is None
    or not MODEL_PATH,
    reason=GPU_REASON,
)


def _run_workload(*, enabled: bool, policy: str):
    from agent_infra import (
        AgentMetadata,
        AgentPrompt,
        ContextSpan,
        ContextType,
        SharingScope,
    )
    from aios import LLM, SamplingParams

    assert MODEL_PATH is not None
    llm = LLM(
        MODEL_PATH,
        enable_agent_prefix_cache=enabled,
        agent_cache_policy=policy,
        enable_cuda_graph=False,
    )
    try:
        text = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Reply with one short word."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_ids = tuple(llm.tokenizer.encode(text))
        prompt = AgentPrompt(
            token_ids=token_ids,
            spans=(
                ContextSpan(
                    0,
                    len(token_ids),
                    ContextType.SYSTEM,
                    SharingScope.GLOBAL,
                    "gpu-smoke:v1",
                ),
            ),
            metadata=AgentMetadata("gpu-agent", "gpu-session", 0, "act"),
        )
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        first = llm.generate([prompt], params)[0]["token_ids"]
        after_first = llm.prefix_cache_metrics()
        second = llm.generate([prompt], params)[0]["token_ids"]
        after_second = llm.prefix_cache_metrics()
        second_hit_tokens = (
            after_second["prefix_cache_hit_tokens"]
            - after_first["prefix_cache_hit_tokens"]
        )
        second_miss_tokens = (
            after_second["prefix_cache_miss_tokens"]
            - after_first["prefix_cache_miss_tokens"]
        )
        return first, second, second_hit_tokens, second_miss_tokens, len(token_ids)
    finally:
        llm.close()


def test_gpu_greedy_output_is_identical_with_lru_and_agent_aware_cache() -> None:
    off = _run_workload(enabled=False, policy="lru")
    lru = _run_workload(enabled=True, policy="lru")
    aware = _run_workload(enabled=True, policy="agent_aware")

    assert off[0] == off[1] == lru[0] == lru[1] == aware[0] == aware[1]
    assert off[2] == 0
    assert lru[2] > 0
    assert aware[2] > 0
    assert lru[3] < lru[4]
    assert aware[3] < aware[4]
