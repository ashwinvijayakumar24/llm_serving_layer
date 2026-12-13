"""
Single-process, single-GPU executor. Behaviour-identical to the pre-0.2
inline scheduler: same ops, same order, same forward call, same argmax.
"""

from __future__ import annotations

import time

import torch

from serving.engine_iface.batch import build_batch_meta, build_token_tensor
from serving.sampling import sample
from serving.scheduler.output import (
    CopyBlock,
    InjectKV,
    ReleaseSwap,
    SchedulerOutput,
    StepResult,
    SwapIn,
    SwapOut,
)
from serving.scheduler.preemption import KVSwapSpace

__all__ = ["UniprocExecutor"]


class UniprocExecutor:
    def __init__(self, model, backend):
        self.model = model
        self.backend = backend
        self._swap: KVSwapSpace | None = None
        self.generator: torch.Generator | None = None   # unseeded sampled rows
        self.kv_connector = None                         # set for a P/D decode server
        self.graph_runner = None                         # set when CUDA graphs are on (0.5)

    @property
    def device(self) -> torch.device:
        return self.model.device

    # -- swap storage -------------------------------------------------------

    def _swap_space(self) -> KVSwapSpace:
        """Built lazily: a RECOMPUTE-only server never touches host memory."""
        if self._swap is None:
            self._swap = KVSwapSpace(self.backend)
        return self._swap

    def swap_block_bytes(self) -> int:
        return self._swap_space().bytes_for(1)

    # -- the step -----------------------------------------------------------

    def execute(self, out: SchedulerOutput) -> StepResult:
        result = StepResult()
        for op in out.ops:
            if isinstance(op, SwapOut):
                t0 = time.perf_counter()
                self._swap_space().stash(op.key, list(op.block_ids))
                result.swap_out_seconds[op.key] = time.perf_counter() - t0
            elif isinstance(op, SwapIn):
                t0 = time.perf_counter()
                self._swap_space().restore(op.key, list(op.block_ids), op.first_block)
                result.swap_in_seconds[op.key] = time.perf_counter() - t0
            elif isinstance(op, ReleaseSwap):
                if self._swap is not None:
                    self._swap.drop(op.key)
            elif isinstance(op, CopyBlock):
                self.backend.copy_block(op.src, op.dst)
            elif isinstance(op, InjectKV):
                if self.kv_connector is None:
                    from serving.pd.connector import KVConnector

                    self.kv_connector = KVConnector()
                self.kv_connector.pull(op.source, op.block_ids, self.backend)
            else:  # pragma: no cover - a new op type without an executor case
                raise TypeError(f"unknown block op {op!r}")

        if not out.has_forward:
            return result

        runner = self.graph_runner
        if runner is not None and runner.can_run(out):
            logits = runner.run(out)                                     # CUDA-graph decode
        else:
            if runner is not None:
                runner.stats["eager_fallbacks"] += 1
            meta = build_batch_meta(out.seqs, device=self.device, page_size=out.page_size)
            tokens = build_token_tensor(out.seqs, device=self.device)
            logits = self.model.forward_varlen(tokens, meta, self.backend)   # (n_seqs, vocab)
        result.next_token_ids = sample(
            logits, out.sampling or None, out.token_index or None, self.generator
        )
        return result
