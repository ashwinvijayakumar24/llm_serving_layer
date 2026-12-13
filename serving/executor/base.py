"""
The executor protocol.

An executor owns everything physical: model weights, the KV pool(s), host swap
storage. The scheduler owns everything logical: queues, block ids, refcounts,
the prefix trie. They meet only at `execute(SchedulerOutput) -> StepResult`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from serving.scheduler.output import SchedulerOutput, StepResult


class Executor(Protocol):
    @property
    def device(self) -> torch.device: ...

    def execute(self, out: SchedulerOutput) -> StepResult:
        """Replay `out.ops` in order, then run the forward pass if there is a batch."""
        ...

    def swap_block_bytes(self) -> int:
        """
        Host bytes one KV block occupies when swapped (K and V, all layers, on
        THIS executor's share of the pool). Raises TypeError if the executor's
        backend has no pool to swap from. The scheduler uses it to keep its
        swap budget without seeing the tensors.
        """
        ...
