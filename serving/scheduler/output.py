"""
The scheduler -> executor contract: what one step asks the GPU(s) to do.

WHY THIS EXISTS
---------------
Until Phase 0.2 the scheduler both DECIDED and EXECUTED: `Scheduler.step()`
built `BatchMeta`, called `model.forward_varlen`, and swap-out copied KV to the
host the moment a victim was chosen. That cannot survive either extension the
project is heading for:

* Tensor parallelism. Every rank holds a slice of every KV block. A swap-out
  must happen on every rank, against the same block ids, in the same order
  relative to the forward pass. A scheduler that executes inline can only do it
  on the GPU it lives on.
* Disaggregated prefill/decode. A request must be able to join the batch with
  KV that arrived from another process — an operation the scheduler requests and
  some executor carries out.

So the scheduler now emits a `SchedulerOutput` — a plain-data plan — and an
`Executor` replays it. The plan is the only thing that crosses that boundary,
which is what lets a multi-process executor broadcast it to N ranks.

THE ORDERING RULE (the part worth defending in a review)
--------------------------------------------------------
`ops` are replayed STRICTLY IN THE ORDER THE SCHEDULER ISSUED THEM, and all of
them before the forward pass. That reproduces the old inline semantics exactly:

* A victim's swap-out is recorded BEFORE its blocks are freed, and replayed
  before the forward pass. Those freed blocks may be handed to another sequence
  later in the same step (decode growth allocates after preemption), but the
  only thing that writes KV is the forward pass, which runs after every op. So
  the copy always reads the victim's KV, never the new owner's.
* A swap-in is recorded when its blocks are allocated (resume runs at the top of
  the step, before preemption), so if the same request is swapped out again in
  the same step, its SwapIn precedes its SwapOut in `ops` — the restore lands
  before the copy that reads it.
* A ReleaseSwap is recorded after the SwapIn that consumed the host copy.

Ops can also be issued between steps (a cancel releases host memory). They wait
in the scheduler's pending list and go out with the next step's plan, even if
that step has no batch to run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from serving.engine_iface.batch import ScheduledSeq
    from serving.sampling import SamplingParams

__all__ = [
    "BlockOp",
    "CopyBlock",
    "EncodeImages",
    "InjectKV",
    "ReleaseSwap",
    "SchedulerOutput",
    "StepResult",
    "SwapIn",
    "SwapOut",
]


@dataclass(frozen=True)
class SwapOut:
    """Copy `block_ids` (logical order) to host storage under `key`."""

    key: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True)
class SwapIn:
    """
    Copy host storage `key` back into `block_ids` (same logical order).

    `first_block` restores a RANGE of the stash: host blocks
    [first_block, first_block + len(block_ids)). Phase 3 OFFLOAD uses it when a
    returning session's leading blocks are still resident in the prefix cache
    and only the evicted tail needs to cross PCIe, and it may stop short of the
    stash's trailing partial block. None (the default) is preemption's
    whole-sequence restore, whose block count must match the stash exactly.
    """

    key: int
    block_ids: tuple[int, ...]
    first_block: int | None = None


@dataclass(frozen=True)
class ReleaseSwap:
    """Drop host storage `key`. Idempotent on the executor side."""

    key: int


@dataclass(frozen=True)
class CopyBlock:
    """Device-side copy of one block's KV, all layers (copy-on-write)."""

    src: int
    dst: int


@dataclass(frozen=True, eq=False)
class InjectKV:
    """
    Fill freshly allocated `block_ids` with KV computed elsewhere (P/D decode
    side). `source` is a connector payload (serving/pd/connector.py): host
    tensors, or a reference into a peer's pool. Replayed like every other op,
    before the forward pass that first reads these blocks.
    """

    key: str
    source: object
    block_ids: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class EncodeImages:
    """
    Run the vision encoder and connector on some tiles of one image (the image
    path's encode stage, serving/scheduler/encode_stage.py).

    `pixel_values` is `(n, 3, tile, tile)` float32 on the CPU: tiles
    `[first_tile, first_tile + n)` of the image whose hash is `key`. The
    executor returns the resulting `(n * tokens_per_tile, hidden)` vectors in
    `StepResult.encoded[job_id]`.

    It is an op, and not a separate call, so that the encoder and the language
    model take turns on the GPU inside one step: ops replay before the forward
    pass. `SchedulerConfig.max_encode_tiles_per_step` bounds the tiles one step
    may carry, the encoder's counterpart of chunked prefill. Like `InjectKV` it
    carries a tensor, so it is uniprocess only.
    """

    job_id: int
    key: int
    pixel_values: object
    first_tile: int = 0

    @property
    def n_tiles(self) -> int:
        return int(self.pixel_values.shape[0])


BlockOp = SwapOut | SwapIn | ReleaseSwap | CopyBlock | InjectKV | EncodeImages


@dataclass
class SchedulerOutput:
    """
    One step's plan. Plain data: no tensors, no references to scheduler state
    that an executor in another process could not reconstruct.

    `seqs` carries `SequenceBlocks` objects for the uniprocess path, because
    batch assembly reads page lists off them. A multi-process executor sends
    the derived plain lists instead (see serving/executor/).
    """

    step: int
    page_size: int
    seqs: list[ScheduledSeq] = field(default_factory=list)
    request_ids: list[str] = field(default_factory=list)
    ops: list[BlockOp] = field(default_factory=list)
    sampling: list[SamplingParams] = field(default_factory=list)
    """Per sequence. All greedy -> the executor takes the plain argmax path."""
    token_index: list[int] = field(default_factory=list)
    """Per sequence: tokens already generated. Keys a seeded request's noise."""
    has_embeds: bool = False
    """True when some sequence carries image vectors to splice this step
    (`ScheduledSeq.embed_sources`). False on every text-only step."""

    @property
    def has_forward(self) -> bool:
        return bool(self.seqs)


@dataclass
class StepResult:
    """What came back: one sampled token per scheduled sequence, plus op timings."""

    next_token_ids: list[int] = field(default_factory=list)
    swap_out_seconds: dict[int, float] = field(default_factory=dict)
    swap_in_seconds: dict[int, float] = field(default_factory=dict)
    encoded: dict[int, object] = field(default_factory=dict)
    """`EncodeImages.job_id` -> `(n_tiles * tokens_per_tile, hidden)` vectors."""
    encode_seconds: dict[int, float] = field(default_factory=dict)
    """`EncodeImages.job_id` -> its share of this step's measured encoder time."""
