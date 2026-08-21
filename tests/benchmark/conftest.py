from __future__ import annotations

import re

import pytest


class FakeTokenizer:
    name_or_path = "fake-tokenizer"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        pieces = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return [self._vocab.setdefault(piece, len(self._vocab) + 1) for piece in pieces]


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()
