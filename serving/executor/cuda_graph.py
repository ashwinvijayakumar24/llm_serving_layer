"""
CUDA-graph decode (Phase 0.5).

WHY
---
results/p04_profile: on H200 an 8B decode step takes ~15.5 ms whether the batch
is 1 or 64, against a ~3.3 ms memory floor. The time is Python launching ~10
kernels per layer × 32 layers. A CUDA graph records that launch sequence once
and replays it with one call, so the per-step host cost stops scaling with the
number of kernels.

WHAT IS CAPTURED
----------------
Only pure-decode steps (every sequence contributes one token), at a fixed set of
padded batch sizes (1, 2, 4, 8, 16, 32, 64 by default). Prefill and mixed steps
stay eager: their shapes vary too much to capture, and they are not the
launch-bound case.

A graph replays the exact kernels with the exact tensor ADDRESSES it saw at
capture time, so every input lives in a static buffer owned by this runner and
is overwritten in place before each replay:

  token ids, RoPE positions (int64) and their int32 copy, the per-token
  sequence index, the CSR page table (indptr / indices / last-page length),
  and the last-token gather index.

Attention goes through a FlashInfer decode wrapper built with
use_cuda_graph=True, whose plan() writes into those same CSR buffers. plan()
runs on the host before every replay (it is a host-side schedule, not a
kernel), which is the FlashInfer-documented pattern.

PADDING
-------
A step with n sequences replays the graph for the smallest captured size P >= n.
Rows n..P-1 are dummies: each owns ONE page, the reserved scratch block, with
length 1 and position 0. Their KV writes land in the scratch block and nowhere
else, and their logits are discarded. The scratch block is taken from the
allocator once and never returned, so no real sequence can ever own it.

WHAT IS GIVEN UP
----------------
Bit-identity with the eager path is not promised. The matmuls run on P rows
instead of n, and cuBLAS may pick a different kernel for a different shape. The
gate (scripts/gate_cuda_graph.py) measures token agreement and the maximum
logit difference rather than assuming either.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["DecodeGraphRunner"]

DEFAULT_SIZES = (1, 2, 4, 8, 16, 32, 64)


@dataclass
class _StaticMeta:
    """The subset of BatchMeta the model reads, backed by static buffers."""

    positions: torch.Tensor
    last_token_ix: torch.Tensor
    n_tokens: int


class _GraphAttention:
    """
    Stands in for the attention backend during capture and replay: same
    append_kv / attend contract, but every tensor it hands FlashInfer is static.
    """

    def __init__(self, base, size: int, max_pages: int, fi):
        dev = base.device
        self.base, self.size, self.fi = base, size, fi
        self.kv_indptr = torch.zeros(size + 1, dtype=torch.int32, device=dev)
        self.kv_indices = torch.zeros(max_pages, dtype=torch.int32, device=dev)
        self.kv_last = torch.ones(size, dtype=torch.int32, device=dev)
        self.batch_idx = torch.arange(size, dtype=torch.int32, device=dev)
        self.pos32 = torch.zeros(size, dtype=torch.int32, device=dev)
        self.ws = torch.zeros(base._decode_ws.numel(), dtype=torch.uint8, device=dev)
        self.wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(
            self.ws, "NHD", use_cuda_graph=True,
            paged_kv_indptr_buffer=self.kv_indptr,
            paged_kv_indices_buffer=self.kv_indices,
            paged_kv_last_page_len_buffer=self.kv_last,
        )

    def plan(self, indptr_h, indices_h, last_h, page_size, scale):
        b = self.base
        self.wrapper.plan(indptr_h, indices_h, last_h, b.n_heads, b.n_kv_heads, b.head_dim,
                          page_size, pos_encoding_mode="NONE", sm_scale=scale,
                          q_data_type=b.dtype, kv_data_type=b.dtype)

    # -- backend contract used by gqa_attention_gpu ---------------------------

    def append_kv(self, layer_idx, k, v, meta):
        b = self.base
        self.fi.append_paged_kv_cache(
            k.contiguous(), v.contiguous(), self.batch_idx, self.pos32,
            (b.k_pool[layer_idx], b.v_pool[layer_idx]),
            self.kv_indices, self.kv_indptr, self.kv_last, "NHD",
        )

    def attend(self, q, layer_idx, scale, meta):
        b = self.base
        return self.wrapper.run(q.contiguous(), (b.k_pool[layer_idx], b.v_pool[layer_idx]))


class DecodeGraphRunner:
    def __init__(self, model, backend, *, scratch_block: int, page_size: int,
                 max_pages_per_seq: int, sizes=DEFAULT_SIZES):
        import flashinfer as fi

        if not backend.k_pool[0].is_cuda:
            raise ValueError("CUDA graphs need a CUDA KV pool")
        self.model, self.backend, self.fi = model, backend, fi
        self.scratch = int(scratch_block)
        self.page_size = page_size
        self.sizes = tuple(sorted(sizes))
        self.max_pages_per_seq = max_pages_per_seq
        self.scale = 1.0 / (model.head_dim ** 0.5)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.attn: dict[int, _GraphAttention] = {}
        self.tokens: dict[int, torch.Tensor] = {}
        self.pos64: dict[int, torch.Tensor] = {}
        self.meta: dict[int, _StaticMeta] = {}
        self.out: dict[int, torch.Tensor] = {}
        self.stats = {"replays": 0, "eager_fallbacks": 0, "padded_rows": 0}
        self._pool = None

    @property
    def max_size(self) -> int:
        return self.sizes[-1]

    # -- capture ------------------------------------------------------------------

    def capture(self) -> None:
        dev = self.backend.device
        for size in reversed(self.sizes):      # largest first: smaller ones reuse its pool
            attn = _GraphAttention(self.backend, size, size * self.max_pages_per_seq, self.fi)
            tokens = torch.zeros(size, dtype=torch.long, device=dev)
            pos64 = torch.zeros(size, dtype=torch.long, device=dev)
            meta = _StaticMeta(positions=pos64,
                               last_token_ix=torch.arange(size, dtype=torch.int32, device=dev),
                               n_tokens=size)
            self.attn[size], self.tokens[size], self.pos64[size], self.meta[size] = (
                attn, tokens, pos64, meta)
            # A legal dummy batch to capture against: every row on the scratch page.
            self._fill(size, [], [], [])
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):                    # warm-up: lazy inits, autotuning
                    self.model.forward_varlen(tokens, meta, attn)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._pool):
                out = self.model.forward_varlen(tokens, meta, attn)
            if self._pool is None:
                self._pool = g.pool()
            self.graphs[size], self.out[size] = g, out
        torch.cuda.synchronize()

    # -- replay -------------------------------------------------------------------

    def can_run(self, out) -> bool:
        """Pure decode, within the captured sizes, page tables within the buffers."""
        n = len(out.seqs)
        return (0 < n <= self.max_size
                and all(s.query_len == 1 for s in out.seqs)
                and all(len(s.blocks.block_ids) <= self.max_pages_per_seq for s in out.seqs))

    def _fill(self, size, token_ids, positions, seqs) -> None:
        """Write one step's inputs into the static buffers for `size` (host->device)."""
        n = len(token_ids)
        pad = size - n
        tok = list(token_ids) + [0] * pad
        pos = list(positions) + [0] * pad
        indptr, indices, last = [0], [], []
        for s in seqs:
            indices.extend(s.block_ids)
            indptr.append(len(indices))
            last.append(s.last_page_len())
        for _ in range(pad):
            indices.append(self.scratch)
            indptr.append(len(indices))
            last.append(1)
        self.tokens[size].copy_(torch.tensor(tok, dtype=torch.long), non_blocking=True)
        self.pos64[size].copy_(torch.tensor(pos, dtype=torch.long), non_blocking=True)
        a = self.attn[size]
        a.pos32.copy_(torch.tensor(pos, dtype=torch.int32), non_blocking=True)
        # plan() copies the CSR into the wrapper's static buffers (and schedules
        # on the host from its own host copy). Passing host tensors avoids a
        # device->host sync inside plan.
        a.plan(torch.tensor(indptr, dtype=torch.int32), torch.tensor(indices, dtype=torch.int32),
               torch.tensor(last, dtype=torch.int32), self.page_size, self.scale)

    def run(self, out) -> torch.Tensor:
        """Logits (n, vocab) for a pure-decode plan. Caller checks can_run first."""
        n = len(out.seqs)
        size = next(s for s in self.sizes if s >= n)
        token_ids = [s.new_token_ids[0] for s in out.seqs]
        positions = [s.kv_len - 1 for s in out.seqs]
        self._fill(size, token_ids, positions, [s.blocks for s in out.seqs])
        self.graphs[size].replay()
        self.stats["replays"] += 1
        self.stats["padded_rows"] += size - n
        return self.out[size][:n]
