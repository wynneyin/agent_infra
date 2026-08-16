"""CPU-side normalization for LLM.generate inputs and cache configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from agent_infra import (
    AgentAwareEvictionPolicy,
    AgentPrompt,
    LRUEvictionPolicy,
    SessionActivityTracker,
    normalize_agent_prompt,
)

from ..core import SamplingParams


@dataclass(frozen=True)
class NormalizedGenerateInputs:
    input_ids: tuple[torch.Tensor, ...]
    agent_prompts: tuple[AgentPrompt | None, ...]


def normalize_generate_inputs(prompts: Sequence[object], tokenizer) -> NormalizedGenerateInputs:
    if not prompts:
        raise ValueError("prompts must contain at least one request")
    kinds = {_prompt_kind(prompt) for prompt in prompts}
    if len(kinds) != 1:
        raise ValueError("generate batch must not mix prompt types")
    kind = kinds.pop()

    input_ids: list[torch.Tensor] = []
    agent_prompts: list[AgentPrompt | None] = []
    for prompt in prompts:
        if kind == "agent":
            assert isinstance(prompt, AgentPrompt)
            normalized = normalize_agent_prompt(prompt)
            input_ids.append(torch.tensor(normalized.token_ids, dtype=torch.int64))
            agent_prompts.append(normalized)
        elif kind == "text":
            assert isinstance(prompt, str)
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(text, return_tensors="pt")[0].to(
                dtype=torch.int64, device="cpu"
            )
            input_ids.append(ids)
            agent_prompts.append(None)
        else:
            assert isinstance(prompt, list)
            if not prompt or any(type(token_id) is not int or token_id < 0 for token_id in prompt):
                raise ValueError("token-list prompts must contain non-negative integers")
            input_ids.append(torch.tensor(prompt, dtype=torch.int64))
            agent_prompts.append(None)
    return NormalizedGenerateInputs(tuple(input_ids), tuple(agent_prompts))


def normalize_sampling_params(
    prompt_count: int,
    sampling_params: SamplingParams | Sequence[SamplingParams] | None,
) -> tuple[SamplingParams, ...]:
    if sampling_params is None:
        return (SamplingParams(),) * prompt_count
    if isinstance(sampling_params, SamplingParams):
        return (sampling_params,) * prompt_count
    params = tuple(sampling_params)
    if len(params) != prompt_count:
        raise ValueError(
            f"sampling_params count {len(params)} does not match {prompt_count} prompts"
        )
    if any(not isinstance(param, SamplingParams) for param in params):
        raise TypeError("all sampling_params entries must be SamplingParams")
    return params


def create_cache_policy(
    policy_name: str,
    *,
    session_tau_seconds: float,
):
    tracker = SessionActivityTracker(tau_seconds=session_tau_seconds)
    if policy_name == "lru":
        return LRUEvictionPolicy(), tracker
    if policy_name == "agent_aware":
        return AgentAwareEvictionPolicy(session_tracker=tracker), tracker
    raise ValueError(
        f"unknown agent_cache_policy {policy_name!r}; expected 'lru' or 'agent_aware'"
    )


def _prompt_kind(prompt: object) -> str:
    if isinstance(prompt, AgentPrompt):
        return "agent"
    if isinstance(prompt, str):
        return "text"
    if isinstance(prompt, list):
        return "tokens"
    raise TypeError(
        "prompts must be all strings, all token lists, or all AgentPrompt objects"
    )
