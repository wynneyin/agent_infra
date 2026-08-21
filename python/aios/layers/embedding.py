from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from aios.core import get_global_ctx
from aios.distributed import divide, get_parallel_context

from .base import BaseOP, _concat_prefix


class Embedding(BaseOP):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        parallel = get_parallel_context()
        self._global_num_embeddings = num_embeddings
        self._local_num_embeddings = divide(
            num_embeddings,
            parallel.tensor_parallel_size,
            "vocabulary size",
        )
        self._vocab_start = parallel.tensor_parallel_rank * self._local_num_embeddings
        self._vocab_end = self._vocab_start + self._local_num_embeddings
        self.weight = torch.empty(self._local_num_embeddings, embedding_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        parallel = get_parallel_context()
        if not parallel.enabled:
            return F.embedding(input_ids, self.weight)
        outside = (input_ids < self._vocab_start) | (input_ids >= self._vocab_end)
        local_ids = (input_ids - self._vocab_start).masked_fill(outside, 0)
        output = F.embedding(local_ids, self.weight)
        output.masked_fill_(outside.unsqueeze(-1), 0)
        return parallel.all_reduce(output, name="embedding")


class LMHead(BaseOP):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        tie_word_embeddings: bool = False,
        tied_embedding: Embedding | None = None,
    ):
        parallel = get_parallel_context()
        self._global_num_embeddings = num_embeddings
        self._local_num_embeddings = divide(
            num_embeddings,
            parallel.tensor_parallel_size,
            "vocabulary size",
        )
        self._tie_word_embeddings = tie_word_embeddings
        self._tied_embedding = tied_embedding
        if not tie_word_embeddings:
            self.weight = torch.empty(self._local_num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(batch.size)
            x = x[indices].contiguous()
        w = self._tied_embedding.weight if self._tie_word_embeddings else self.weight
        local_logits = F.linear(x, w)
        return get_parallel_context().all_gather_last_dim(
            local_logits, name="lm_head_logits"
        )

    def load_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if self._tie_word_embeddings:
            # Pop lm_head.weight if present (tied to embedding)
            key = _concat_prefix(prefix, "weight")
            if key in state_dict:
                state_dict.pop(key)
        else:
            super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    def state_dict(
        self,
        *,
        prefix: str = "",
    ) -> Dict[str, torch.Tensor]:
        if self._tie_word_embeddings:
            return {}
        return super().state_dict(prefix=prefix)
