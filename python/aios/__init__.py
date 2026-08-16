from __future__ import annotations

from aios.core import SamplingParams, clear_global_ctx

__all__ = ["LLM", "Sampler", "SamplingParams", "clear_global_ctx"]


def __getattr__(name: str):
    if name == "LLM":
        from aios.llm import LLM

        return LLM
    if name == "Sampler":
        from aios.engine import Sampler

        return Sampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
