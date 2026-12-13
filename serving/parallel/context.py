"""
ParallelContext: what a tensor-parallel rank needs to know, and the collectives.

Megatron-style TP on a dense Llama needs exactly two collectives:

* `all_reduce(x)` after each ROW-parallel matmul (o_proj, down_proj). Each rank
  holds a slice of the input features, so each produces a partial sum of the
  full output; the sum over ranks is the real output. Two per layer per step.
* `all_gather_last_dim(x)` once per step after the vocab-sharded lm_head, so
  the sampler sees full-vocabulary logits.

`single_process()` returns a context whose collectives are identity functions,
so the TP=1 code path is the same code with the collectives compiled out — not
a second implementation that could drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

__all__ = ["ParallelContext", "single_process"]


@dataclass
class ParallelContext:
    rank: int = 0
    world_size: int = 1
    group: Any = None
    """torch.distributed process group for the TP collectives (None = default group)."""
    reduce_in_fp32: bool = False
    """
    Upcast before all-reduce. Used by the CPU gloo tests, where half-precision
    reduction support varies; production NCCL reduces in the activation dtype,
    as vLLM does. Changing it changes numerics, so it is recorded per run.
    """
    stats: dict[str, int] = field(default_factory=lambda: {"all_reduce": 0, "all_gather": 0})

    @property
    def is_parallel(self) -> bool:
        return self.world_size > 1

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return x
        import torch.distributed as dist

        self.stats["all_reduce"] += 1
        if self.reduce_in_fp32 and x.dtype != torch.float32:
            y = x.float()
            dist.all_reduce(y, group=self.group)
            return y.to(x.dtype)
        dist.all_reduce(x, group=self.group)
        return x

    def all_gather_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return x
        import torch.distributed as dist

        self.stats["all_gather"] += 1
        parts = [torch.empty_like(x) for _ in range(self.world_size)]
        dist.all_gather(parts, x.contiguous(), group=self.group)
        return torch.cat(parts, dim=-1)

    def shard(self, n: int, what: str) -> tuple[int, int]:
        """[start, end) of this rank's even share of `n` units. Refuses uneven splits."""
        if n % self.world_size != 0:
            raise ValueError(
                f"{what}={n} is not divisible by tp={self.world_size}. Uneven head "
                "splits would need padding or per-rank head counts; not supported."
            )
        per = n // self.world_size
        return self.rank * per, (self.rank + 1) * per


def single_process() -> ParallelContext:
    return ParallelContext()
