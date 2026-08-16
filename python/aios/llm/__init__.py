from __future__ import annotations

__all__ = ["LLM"]


def __getattr__(name: str):
    if name == "LLM":
        from .llm import LLM

        return LLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
