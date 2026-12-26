"""
Batch assembly — scheduler state -> `BatchMeta`.

This module is the ONLY place in the serving layer that knows the attention
backend's addressing conventions. Above it, the scheduler manipulates
`SequenceBlocks` objects holding plain `list[int]` page ids; below it, a backend
dereferences CSR page tables and flat slot indices. Everything the engine's
`forward_varlen()` needs about "where does this token live and what may it see"
is decided here, once per step.

That concentration is deliberate (docs/ARCHITECTURE.md §2.3.1): when FlashInfer's
real API turned out to want a CSR triple rather than a padded block-table matrix,
the cost was a change *in this file* and nowhere else. The price of that
concentration is that this file must be exhaustively correct, because every
mistake it can make is SILENT — wrong attention, fluent output, no exception, no
metric movement.

THE THREE THINGS THAT GO WRONG HERE
-----------------------------------
1. **Positions are absolute, not chunk-relative.** A sequence whose KV length is
   40 after appending 8 tokens contributes positions 32..39. Emitting 0..7
   instead is the chunked-prefill bug the engine's `BatchMeta` docstring calls
   out: harmless while prefill runs exactly once per request, catastrophic and
   invisible the moment a prompt is split into chunks. RoPE indexes `cos[
   positions]`, so wrong positions produce plausible text with a wrong attention
   geometry.

2. **`kv_last_page_len` lives in [1, page_size], never 0.** A sequence whose
   length is an exact multiple of `page_size` reports `page_size`. Reporting 0
   silently drops a whole page of keys. `SequenceBlocks.last_page_len()` already
   gets this right; `build_csr` just carries it, and `validate()` re-checks it.

3. **`slot_mapping` must agree with the block table.** For logical position `p`,
   `slot == block_ids[p // page_size] * page_size + (p % page_size)`. Physical
   pages are NOT contiguous — the allocator hands out whatever is free — so any
   code that "optimises" this into `base + p` is wrong on every fragmented pool
   and right on every trivially-allocated test. `slots_for_new_tokens()` is the
   single source of truth; this module never recomputes the arithmetic itself.

ORDERING CONTRACT
-----------------
`ScheduledSeq.blocks` must ALREADY have been grown (`blocks.append(n)`) to
include this step's tokens before assembly runs. Assembly is a pure read of
scheduler state — it allocates nothing, mutates nothing, and can therefore be
retried. `kv_lens[i]` is `blocks.num_tokens`, i.e. the length AFTER the append,
exactly as the `BatchMeta` field doc specifies.

CPU-ONLY BY CONSTRUCTION
------------------------
Every index is computed in Python `int`s and handed to `torch.tensor(...,
device=device)` once per field. This is a handful of small H2D copies per step
against a multi-millisecond forward pass, and it keeps the arithmetic testable
with no GPU. If it ever shows up in a profile the fix is pinned-memory staging
buffers, not moving the arithmetic onto the device.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from engine.attention_backend import BatchMeta

from serving.memory.block_table import SequenceBlocks, build_csr

__all__ = [
    "EmbedSpan",
    "ScheduledSeq",
    "build_batch_meta",
    "build_embed_override",
    "build_token_inputs",
    "build_token_tensor",
]

# Layout of a virtual id (serving/multimodal/virtual_ids.py), repeated here as
# two constants so the hot loop below does no function call per token.
# tests/test_mm_isolation.py asserts they equal that module's.
_VID_INDEX_BITS = 11
_VID_INDEX_MASK = (1 << _VID_INDEX_BITS) - 1


# `positions` is int64 because it indexes the RoPE tables directly
# (`cos[positions]`), and torch requires int64 for index tensors. Every other
# metadata tensor is int32 by the BatchMeta contract — they are consumed by
# kernels, and FlashInfer's CSR arguments are int32.
POSITIONS_DTYPE = torch.int64


@dataclass
class ScheduledSeq:
    """
    One sequence's contribution to one forward pass.

    blocks
        The sequence's block table, ALREADY grown to include this step's tokens.
        `blocks.num_tokens` is therefore the post-append KV length, which is what
        `BatchMeta.kv_lens` wants. Assembly never calls `append()` itself: the
        scheduler must decide admission and preemption before it knows a batch is
        runnable, and an assembler that allocates could fail halfway through
        building a batch it has no way to unwind.

    new_token_ids
        The token ids this sequence contributes THIS step, in order. Length is
        the sequence's `query_len`: 1 for a decode, many for a prefill chunk.
        These are packed into the flat token axis by `build_token_tensor` in the
        same sequence order used for every other field.

    wants_logits
        Whether this step needs next-token logits for this sequence. False for a
        non-final prefill chunk, where there is nothing to sample yet. Carried
        because `last_token_ix` is always emitted (the field is not optional and
        the gather is cheap), so the flag is the only place that distinction can
        live; a sampler reads it to decide which rows of the logits matrix are
        real. It does not affect any tensor this module builds.
    """

    blocks: SequenceBlocks
    new_token_ids: list[int] = field(default_factory=list)
    wants_logits: bool = True
    embed_sources: Mapping[int, torch.Tensor] | None = None
    """
    Image requests only, and only on a PREFILL step: image hash -> that image's
    encoded vectors, `(n_image_tokens, hidden)`. `new_token_ids` may then hold
    virtual ids (negative integers, serving/multimodal/virtual_ids.py), and
    `build_token_inputs` turns each one into "row r of the batch takes vector i
    of image h". None for every text-only sequence and for every decode step,
    which is what keeps those on the old code path.
    """

    # -- derived, and the two definitions everything else is built from --------

    @property
    def query_len(self) -> int:
        """New tokens contributed this step."""
        return len(self.new_token_ids)

    @property
    def kv_len(self) -> int:
        """Total KV length AFTER this step's append."""
        return self.blocks.num_tokens

    @property
    def start_position(self) -> int:
        """
        Absolute position of this step's FIRST token.

        `kv_len - query_len`. This one subtraction is the entire chunked-prefill
        fix: the sequence's history is `[0, kv_len - query_len)` and this step
        appends on top of it, so the first new token sits at index
        `kv_len - query_len`, not at 0.
        """
        return self.kv_len - self.query_len

    def positions(self) -> list[int]:
        """ABSOLUTE RoPE positions of this step's tokens: `K-q .. K-1`."""
        return list(range(self.start_position, self.kv_len))


def _check_seq(i: int, s: ScheduledSeq) -> None:
    """
    Reject inputs whose downstream failure would be silent.

    These fire before any tensor is built, so the error names the offending
    sequence rather than surfacing as a shape mismatch fifteen frames deeper.
    """
    if s.blocks.is_freed:
        raise ValueError(
            f"seq {i} (seq_id={s.blocks.seq_id}) has been freed; its blocks may already "
            "belong to another sequence. Scheduling it would read someone else's KV."
        )
    q = s.query_len
    k = s.kv_len
    if q <= 0:
        raise ValueError(
            f"seq {i} (seq_id={s.blocks.seq_id}) contributes {q} tokens. A sequence that "
            "contributes nothing must not appear in the batch: it would occupy a "
            "cu_query_lens slot with an empty token range and make last_token_ix point "
            "at another sequence's token."
        )
    if q > k:
        raise ValueError(
            f"seq {i} (seq_id={s.blocks.seq_id}) contributes {q} tokens but its block "
            f"table holds only {k}. blocks.append() must run BEFORE assembly — kv_lens "
            "is the length AFTER the append."
        )
    if k > s.blocks.capacity:
        raise ValueError(
            f"seq {i} (seq_id={s.blocks.seq_id}) claims kv_len={k} but its "
            f"{s.blocks.num_blocks} blocks hold only {s.blocks.capacity} tokens."
        )


def build_token_tensor(seqs: list[ScheduledSeq], device) -> torch.Tensor:
    """
    Pack every sequence's new token ids along ONE axis, in sequence order.

    Returns `(tokens,) int64` — int64 because this tensor is used as an index
    into the embedding table (`w[...][ids]`), and torch requires int64 there.

    The packing order is the contract: sequence `i` owns
    `[cu_query_lens[i], cu_query_lens[i+1])` of this tensor and of every other
    per-token field (`positions`, `batch_indices`, `slot_mapping`). Build them
    from the same `seqs` list, in the same order, or the batch is quietly wrong.

    TEXT ONLY. A negative id here is a virtual id (an image position) that
    reached the embedding lookup without its vectors, and it is refused: torch
    does not fail on a negative index, it reads from the END of the table, so
    the request would get a fluent answer about no image at all. Image
    sequences go through `build_token_inputs`.
    """
    flat: list[int] = []
    for i, s in enumerate(seqs):
        _check_seq(i, s)
        flat.extend(s.new_token_ids)
    if flat and min(flat) < 0:
        i = next(i for i, s in enumerate(seqs) if min(s.new_token_ids) < 0)
        raise ValueError(
            f"seq {i} (seq_id={seqs[i].blocks.seq_id}) carries a virtual id (an image "
            "position) but no image vectors were scheduled with it. Refusing the "
            "forward pass: a negative index silently reads the end of the embedding "
            "table."
        )
    return torch.tensor(flat, dtype=torch.int64, device=device)


@dataclass(frozen=True)
class EmbedSpan:
    """Rows `[row, row + length)` of the packed token axis take
    `vectors[start : start + length]`."""

    row: int
    length: int
    vectors: torch.Tensor
    start: int


def build_token_inputs(
    seqs: list[ScheduledSeq], device, image_token_id: int | None
) -> tuple[torch.Tensor, list[EmbedSpan]]:
    """
    `build_token_tensor` for a batch in which some sequence carries image
    positions. Returns the token tensor and the spans to splice.

    Every virtual id is replaced by `image_token_id` (the model's `<image>`
    placeholder), so the embedding lookup is given a real row, and one
    `EmbedSpan` is emitted per run of consecutive vectors of one image. A run
    ends at a tile's marker tokens or at the end of the chunk, so a prefill
    chunk boundary inside an image needs no special case: the next chunk's
    first span simply starts at a later vector.

    Raises `ValueError`, before any tensor is built, when a virtual id cannot be
    resolved: the sequence has no `embed_sources`, the image's hash is not in
    them, or the index is past the end of that image's vectors.
    """
    flat: list[int] = []
    spans: list[EmbedSpan] = []
    for i, s in enumerate(seqs):
        _check_seq(i, s)
        ids = s.new_token_ids
        if min(ids) >= 0:
            flat.extend(ids)
            continue
        if image_token_id is None:
            raise ValueError(
                f"seq {i} (seq_id={s.blocks.seq_id}) carries a virtual id but this "
                "model has no image placeholder token")
        sources = s.embed_sources
        if sources is None:
            raise ValueError(
                f"seq {i} (seq_id={s.blocks.seq_id}) carries a virtual id (an image "
                "position) but no image vectors were scheduled with it")
        base = len(flat)
        run_hash, run_start, run_row, run_len = -1, 0, 0, 0
        run_vec: torch.Tensor | None = None
        for j, t in enumerate(ids):
            if t >= 0:
                flat.append(t)
                continue
            value = -t - 1
            h, idx = value >> _VID_INDEX_BITS, value & _VID_INDEX_MASK
            if run_vec is not None and h == run_hash and idx == run_start + run_len \
                    and base + j == run_row + run_len:
                run_len += 1
            else:
                if run_vec is not None:
                    spans.append(EmbedSpan(run_row, run_len, run_vec, run_start))
                vec = sources.get(h)
                if vec is None:
                    raise ValueError(
                        f"seq {i} (seq_id={s.blocks.seq_id}): no vectors for image "
                        f"{h:032x} at chunk offset {j}; its virtual id cannot be "
                        "resolved")
                run_hash, run_start, run_row, run_len, run_vec = h, idx, base + j, 1, vec
            if idx >= run_vec.shape[0]:
                raise ValueError(
                    f"seq {i} (seq_id={s.blocks.seq_id}): virtual id asks for vector "
                    f"{idx} of image {h:032x}, which has only {run_vec.shape[0]}")
            flat.append(image_token_id)
        if run_vec is not None:
            spans.append(EmbedSpan(run_row, run_len, run_vec, run_start))
    return torch.tensor(flat, dtype=torch.int64, device=device), spans


def build_embed_override(
    spans: list[EmbedSpan], device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Spans -> `(rows int64, values)` for `forward_varlen(embed_rows=, embed_values=)`."""
    rows: list[int] = []
    for sp in spans:
        rows.extend(range(sp.row, sp.row + sp.length))
    values = torch.cat([sp.vectors[sp.start:sp.start + sp.length].to(device) for sp in spans])
    return torch.tensor(rows, dtype=torch.int64, device=device), values


def build_batch_meta(
    seqs: list[ScheduledSeq],
    device,
    page_size: int,
    dtype_index: torch.dtype = torch.int32,
    validate: bool | str = True,
) -> BatchMeta:
    """
    Turn scheduler state into the `BatchMeta` the engine's `forward_varlen()`
    consumes.

    Parameters
    ----------
    seqs
        Sequences in batch order. This order defines the token axis, the CSR row
        order, and the row order of the returned logits. Must be non-empty (see
        below).
    device
        Where the metadata tensors are built. Must be the model's device: the
        engine indexes `cos[positions]` with no implicit transfer.
    page_size
        Tokens per physical page. Must equal every sequence's `blocks.block_size`
        — a mismatch would make `slot_mapping` and the CSR disagree about page
        geometry, which is exactly the silent class of bug this layer exists to
        prevent, so it is checked rather than assumed.
    dtype_index
        Dtype for the index/metadata tensors. int32 per the contract; exposed
        only so a backend that genuinely needs int64 CSR can ask for it.
        `positions` is ALWAYS int64 regardless — it indexes the RoPE tables.
    validate
        True (default): check every structural invariant on the HOST lists,
        before anything is uploaded: the same checks `BatchMeta.validate()`
        makes, without its per-sequence device reads. "device": additionally
        run `meta.validate()` on the built tensors (tests). False: skip.

        `meta.validate()` is no longer the default because it reads four scalars
        per sequence back from the GPU, each one a device sync. At batch 64
        that was ~3.5 ms per step, 18% of an 8B decode step on H200
        (results/p04_profile). The invariants did not change, only where they
        are checked.

    Raises
    ------
    ValueError
        On an empty batch, on a sequence contributing zero tokens, on a sequence
        whose block table has not been grown yet, or on a page_size mismatch.

        EMPTY BATCH IS AN ERROR, NOT AN EMPTY BATCH. `BatchMeta` with
        `n_seqs == 0` would pass most of `validate()` (the per-sequence loop runs
        zero times) but `kv_last_page_len.min()` on an empty tensor raises deep
        inside torch, and a zero-token forward pass is meaningless work. The
        scheduler already knows whether it has anything to run; making it say so
        here is cheaper than making every backend defend against a null step.
    """
    if not seqs:
        raise ValueError(
            "build_batch_meta() called with an empty sequence list. A step with no "
            "sequences is a scheduler bug, not a valid batch — skip the forward pass."
        )
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")

    query_lens: list[int] = []
    kv_lens: list[int] = []
    positions: list[int] = []
    batch_indices: list[int] = []
    slot_mapping: list[int] = []
    cu_query_lens: list[int] = [0]  # exclusive prefix sum; always starts at 0
    last_token_ix: list[int] = []

    for i, s in enumerate(seqs):
        _check_seq(i, s)
        if s.blocks.block_size != page_size:
            raise ValueError(
                f"seq {i} (seq_id={s.blocks.seq_id}) has block_size="
                f"{s.blocks.block_size} but the batch declares page_size={page_size}. "
                "slot_mapping and the CSR page table would describe different geometries."
            )

        q = s.query_len
        k = s.kv_len

        query_lens.append(q)
        kv_lens.append(k)

        # ABSOLUTE positions: K-q .. K-1. See the module docstring, point 1.
        # A chunk starting at absolute position 32 carries 32.., never 0...
        positions.extend(s.positions())

        # Which sequence owns each token. Derivable from cu_query_lens, but
        # FlashInfer's append API consumes it directly, so materialise it once
        # per step rather than per layer.
        batch_indices.extend([i] * q)

        # Physical slot per new token. Delegated to SequenceBlocks so the
        # page-indirection arithmetic exists in exactly one place and works on a
        # fragmented pool where consecutive positions land on distant pages.
        slot_mapping.extend(s.blocks.slots_for_new_tokens(q))

        # Exclusive prefix sum: sequence i owns tokens [cu[i], cu[i+1]).
        cu_query_lens.append(cu_query_lens[-1] + q)

        # The final token of this sequence on the packed axis — where logits are
        # wanted. In a ragged batch "the last token" is a gather, not a slice.
        # It is the last index of this sequence's half-open range, hence -1.
        last_token_ix.append(cu_query_lens[-1] - 1)

    # CSR page table. build_csr concatenates each sequence's block_ids and takes
    # the prefix sum, and carries last_page_len (which is in [1, page_size] by
    # SequenceBlocks' own invariant — an exact multiple reports page_size, not 0).
    kv_indptr, kv_indices, kv_last_page_len = build_csr([s.blocks for s in seqs])

    if validate:
        _validate_host(query_lens, kv_lens, cu_query_lens, kv_indptr, kv_indices,
                       kv_last_page_len, batch_indices, slot_mapping, last_token_ix,
                       page_size)

    # ONE host->device copy for every int32 field, then views. Nine separate
    # torch.tensor(..., device=cuda) calls were nine synchronous uploads.
    fields = (query_lens, cu_query_lens, kv_lens, last_token_ix, kv_indptr, kv_indices,
              kv_last_page_len, batch_indices, slot_mapping)
    flat = torch.tensor([v for f in fields for v in f], dtype=dtype_index).to(device)
    views, off = [], 0
    for f in fields:
        views.append(flat[off:off + len(f)])
        off += len(f)
    (q_t, cu_t, kv_t, last_ix_t, indptr_t, indices_t, last_page_t, bidx_t, slot_t) = views

    meta = BatchMeta(
        query_lens=q_t,
        cu_query_lens=cu_t,
        kv_lens=kv_t,
        positions=torch.tensor(positions, dtype=POSITIONS_DTYPE).to(device),
        last_token_ix=last_ix_t,
        kv_indptr=indptr_t,
        kv_indices=indices_t,
        kv_last_page_len=last_page_t,
        batch_indices=bidx_t,
        slot_mapping=slot_t,
        page_size=page_size,
        # A hint, never a correctness input: True when ANY sequence contributes
        # more than one token, so a mixed prefill+decode batch is prefill-shaped.
        is_prefill=any(q > 1 for q in query_lens),
    )

    if validate == "device":
        meta.validate()
    return meta


def _validate_host(query_lens, kv_lens, cu, kv_indptr, kv_indices, last_page, batch_indices,
                   slot_mapping, last_token_ix, page_size) -> None:
    """
    `BatchMeta.validate()`'s invariants, checked on host lists, raising
    ValueError. tests/test_batch_assembly.py builds corrupted inputs and
    requires this checker and the device one to reject the same cases.
    """
    n, t = len(query_lens), (cu[-1] if cu else 0)
    if n == 0 or t == 0:
        raise ValueError("BatchMeta describes an empty batch")
    if len(kv_lens) != n or len(last_token_ix) != n or len(cu) != n + 1:
        raise ValueError("per-sequence fields disagree on n_seqs")
    if len(batch_indices) != t or len(slot_mapping) != t:
        raise ValueError("per-token fields disagree on n_tokens")
    if cu[0] != 0 or kv_indptr[0] != 0:
        raise ValueError("cu_query_lens and kv_indptr must start at 0")
    if len(kv_indptr) != n + 1 or kv_indptr[-1] != len(kv_indices):
        raise ValueError("kv_indptr[-1] must equal len(kv_indices)")
    if len(last_page) != n or min(last_page) < 1 or max(last_page) > page_size:
        raise ValueError(f"kv_last_page_len must lie in [1, {page_size}]")
    for i in range(n):
        pages = kv_indptr[i + 1] - kv_indptr[i]
        expected = (kv_lens[i] + page_size - 1) // page_size
        if pages != expected:
            raise ValueError(f"seq {i}: {pages} pages allocated but kv_len={kv_lens[i]} "
                             f"needs {expected}")
        tail = kv_lens[i] - (pages - 1) * page_size
        if last_page[i] != tail:
            raise ValueError(f"seq {i}: kv_last_page_len={last_page[i]} but kv_len="
                             f"{kv_lens[i]} over {pages} pages implies {tail}")
