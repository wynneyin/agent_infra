from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from aios.distributed import divide, get_parallel_context

from .base import BaseOP


class Linear(BaseOP):
    def __init__(self, input_size: int, output_size: int, has_bias: bool = False):
        self.weight = torch.empty(output_size, input_size)
        self.bias = torch.empty(output_size) if has_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LinearQKVMerged(Linear):
    """One packed projection for Q, K, and V.

    The packed layout is ``[Q | K | V]`` on the output dimension. Under tensor
    parallelism each branch is independently sharded before local packing.
    """

    def __init__(
        self,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        has_bias: bool = False,
    ) -> None:
        tp_size = get_parallel_context().tensor_parallel_size
        self.q_size = divide(q_size, tp_size, "q projection size")
        self.kv_size = divide(kv_size, tp_size, "kv projection size")
        self.global_q_size = q_size
        self.global_kv_size = kv_size
        super().__init__(hidden_size, self.q_size + 2 * self.kv_size, has_bias)


class LinearColParallelMerged(Linear):
    """One packed column projection for independent output branches.

    For Qwen3 SwiGLU this is ``[gate | up]``. Each branch is independently
    sharded so local packing never mixes branch boundaries.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: Sequence[int],
        has_bias: bool = False,
    ) -> None:
        tp_size = get_parallel_context().tensor_parallel_size
        self.global_output_sizes = tuple(output_sizes)
        self.output_sizes = tuple(
            divide(size, tp_size, "column-parallel output size")
            for size in output_sizes
        )
        super().__init__(input_size, sum(self.output_sizes), has_bias)


class LinearRowParallel(Linear):
    """Shard a linear weight on its input dimension and reduce local outputs."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        has_bias: bool = False,
        collective_name: str = "row_parallel",
    ) -> None:
        self.global_input_size = input_size
        self._collective_name = collective_name
        local_input_size = divide(
            input_size,
            get_parallel_context().tensor_parallel_size,
            "row-parallel input size",
        )
        super().__init__(local_input_size, output_size, has_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.linear(x, self.weight, None)
        get_parallel_context().all_reduce(output, name=self._collective_name)
        if self.bias is not None:
            output.add_(self.bias)
        return output
