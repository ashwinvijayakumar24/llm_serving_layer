"""
Single-process, single-GPU executor. Behaviour-identical to the pre-0.2
inline scheduler: same ops, same order, same forward call, same argmax.
"""

from __future__ import annotations

import time

import torch

from serving.engine_iface.batch import (
    build_batch_meta,
    build_embed_override,
    build_token_inputs,
    build_token_tensor,
)
from serving.sampling import sample
from serving.scheduler.output import (
    CopyBlock,
    EncodeImages,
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
        # Image path. `vision` turns tiles into vectors: any object with
        # `encode(pixel_values) -> (n_tiles, tokens_per_tile, hidden)` on the
        # model.s device (serving/model/vision.py `VisionEncoder`). None on a
        # text-only server, where an EncodeImages op is an error.
        self.vision = None
        self.image_token_id: int | None = getattr(
            getattr(model, "profile", None), "image_token_id", None)
        self.encode_stats = {"calls": 0, "tiles": 0, "seconds": 0.0}
        self.max_encode_batch_tiles = 32
        """Tiles per ENCODER CALL. Bounds the encoder's activation memory (about
        32 MB per tile in fp16) when no per-step tile cap is set and many image
        requests arrive at once: the step's tiles are then encoded in several
        calls, one after another. serving/memory/sizing.py reserves for it."""

    supports_images = True
    """This executor can splice image vectors into a prefill (tensor-parallel
    and prefill/decode-split executors cannot; the scheduler asks)."""

    @property
    def device(self) -> torch.device:
        return self.model.device

    # -- image path ---------------------------------------------------------

    def _encode(self, ops: list[EncodeImages], result: StepResult) -> None:
        """
        One encoder call for every tile planned this step, whichever images and
        requests they belong to (row t of the output depends only on tile t).
        """
        if self.vision is None:
            raise RuntimeError(
                "the plan holds an EncodeImages op but this executor has no vision "
                "encoder (text-only server)")
        t0 = time.perf_counter()
        pixels = ops[0].pixel_values if len(ops) == 1 else torch.cat(
            [op.pixel_values for op in ops])
        step = max(1, self.max_encode_batch_tiles)
        if pixels.shape[0] <= step:
            vectors = self.vision.encode(pixels)         # (tiles, per_tile, hidden)
        else:
            vectors = torch.cat([self.vision.encode(pixels[i:i + step])
                                 for i in range(0, pixels.shape[0], step)])
        if vectors.is_cuda:
            # So the timer below measures the encoder and not its launch.
            torch.cuda.synchronize(vectors.device)
        dt = time.perf_counter() - t0
        total = vectors.shape[0]
        at = 0
        for op in ops:
            n = op.n_tiles
            # reshape of a contiguous slice; `.contiguous()` gives a one-op image
            # a tensor that owns exactly its own storage (the image cache's
            # byte accounting relies on that).
            chunk = vectors[at:at + n].reshape(n * vectors.shape[1], vectors.shape[2])
            result.encoded[op.job_id] = chunk if len(ops) == 1 else chunk.clone()
            result.encode_seconds[op.job_id] = dt * n / total
            at += n
        self.encode_stats["calls"] += 1
        self.encode_stats["tiles"] += total
        self.encode_stats["seconds"] += dt

    def _forward_with_images(self, out: SchedulerOutput) -> torch.Tensor:
        """
        The forward pass for a step in which some sequence carries image
        positions. Tokens (and the check that every virtual id resolves) come
        first, so an unresolved id raises before anything touches the KV pool.
        """
        tokens, spans = build_token_inputs(out.seqs, self.device, self.image_token_id)
        meta = build_batch_meta(out.seqs, device=self.device, page_size=out.page_size)
        if not spans:
            return self.model.forward_varlen(tokens, meta, self.backend)
        rows, values = build_embed_override(spans, self.device)
        return self.model.forward_varlen(tokens, meta, self.backend,
                                         embed_rows=rows, embed_values=values)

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
        encodes: list[EncodeImages] | None = None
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
            elif isinstance(op, EncodeImages):
                # Gathered and run as one batch below: the encoder reads and
                # writes no KV, so its order among the block ops is free.
                if encodes is None:
                    encodes = []
                encodes.append(op)
            else:  # pragma: no cover - a new op type without an executor case
                raise TypeError(f"unknown block op {op!r}")

        if encodes:
            self._encode(encodes, result)

        if not out.has_forward:
            return result

        runner = self.graph_runner
        if out.has_embeds:
            # Image prefill: always eager. Checked BEFORE the graph runner,
            # which would feed a one-token chunk's virtual id as a real index.
            if runner is not None:
                runner.stats["eager_fallbacks"] += 1
            logits = self._forward_with_images(out)
        elif runner is not None and runner.can_run(out):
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
