"""
Iteration-level scheduler — continuous batching.

WHAT CONTINUOUS BATCHING ACTUALLY IS
------------------------------------
Static batching collects N requests, runs them together until *all* of them
finish, then starts the next batch. A sequence that produces 20 tokens sits in
the batch doing nothing while a sequence producing 400 tokens finishes. Its
slot is occupied and useless. With a long-tailed output-length distribution —
which real traffic has — most of the batch is idle most of the time.

Continuous batching (Orca, OSDI 2022) makes the batch composition a per-step
decision instead of a per-batch one. After every forward pass: retire whatever
finished, admit whatever fits. A finished sequence's slot is reused on the very
next step rather than at the end of the batch.

The unit of scheduling is one decode step, not one request. Everything else
here follows from that.

WHY THIS IS SEPARATE FROM THE ENGINE
------------------------------------
`engine/scheduler.py` is named "scheduler" but is a single-request loop
(`generate()`, :11-45): prefill, then decode until EOS, one sequence, no queue,
no admission, no memory pressure. That is the correct primitive for a reference
implementation and the wrong shape for a server. This file is what "scheduler"
means once more than one request exists.

PREEMPTION (PHASE 3)
--------------------
Admission is watermark-gated, but the watermark is a static reservation against
dynamic growth: it cannot be sized for "every running sequence crosses a page
boundary on the same step" without admitting almost nothing. So the scheduler
admits optimistically and keeps a mechanism that can always make room.

The trigger is a PRE-STEP check (`_preempt_if_needed`): compute the blocks this
step would need across the running batch, compare against free blocks, and if it
does not fit, DO NOT enter the forward pass — preempt first. Discovering the
shortfall inside `blocks.append()` mid-assembly would mean unwinding a
half-built batch, which is exactly the code path nobody gets right.

Policy (recompute vs swap), victim selection (LIFO) and the starvation guard
live in `preemption.py`; this file owns the trigger, the request-state
transitions, and resume. The correctness argument is written out at
`_preempt_recompute` — it is the one place an off-by-one produces fluent, wrong
text (R3).

The radix prefix cache is Phase 4 and has landed. `_reuse_cached_prefix` is the
seam it attaches at: an optional `RadixCache` is passed to the constructor, and
with none passed every path below behaves exactly as it did in Phase 3.
"""

from __future__ import annotations

import collections
import gc as _gc
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from serving.cache.radix import attach_prefix
from serving.engine_iface.batch import ScheduledSeq
from serving.memory.block_table import SequenceBlocks
from serving.multimodal.image_cache import ImageCache
from serving.sampling import GREEDY, SamplingParams
from serving.scheduler.encode_stage import EncodeStage, ImageTimings, RequestImage
from serving.scheduler.output import (
    BlockOp,
    InjectKV,
    ReleaseSwap,
    SchedulerOutput,
    StepResult,
    SwapIn,
    SwapOut,
)
from serving.scheduler.preemption import (
    PreemptionPolicy,
    PreemptionStats,
    SwapLedger,
    SwapSpaceFull,
    SwapTicket,
    select_victim,
)

if TYPE_CHECKING:
    from serving.cache.radix import RadixCache
    from serving.memory.allocator import BlockAllocator

__all__ = [
    "Scheduler",
    "SchedulerConfig",
    "Request",
    "RequestImage",
    "RequestState",
    "StepStats",
    "PreemptionPolicy",
    "PreemptionStats",
]


# Python garbage-collection pause time, accumulated process-wide, so a step can
# report how much of its wall time was a GC pass (gc.callbacks start/stop).
_GC_PAUSE = [0.0, 0.0]          # [total seconds, start time of the current pass]


def _gc_callback(phase: str, info: dict) -> None:
    if phase == "start":
        _GC_PAUSE[1] = time.perf_counter()
    elif _GC_PAUSE[1]:
        _GC_PAUSE[0] += time.perf_counter() - _GC_PAUSE[1]
        _GC_PAUSE[1] = 0.0


if _gc_callback not in _gc.callbacks:
    _gc.callbacks.append(_gc_callback)

# Llama 3 stop ids: the DEFAULT for `SchedulerConfig.stop_ids`. A server for
# another model family sets that field from its profile (serving/model/profile.py).
EOS_IDS = {128001, 128008, 128009}


class RequestState(StrEnum):
    ENCODING = "encoding"    # has images whose vectors do not exist yet (encode_stage.py)
    WAITING = "waiting"      # admitted to the queue, no blocks yet
    PREFILL = "prefill"      # blocks held, prompt not fully processed
    DECODE = "decode"        # prompt done, generating
    SWAPPED = "swapped"      # preempted; KV parked on the host, no GPU blocks
    FINISHED = "finished"    # EOS or max_tokens
    CANCELLED = "cancelled"  # client disconnected
    FAILED = "failed"


@dataclass
class Request:
    """
    One request's full lifetime inside the scheduler.

    `prompt_ids` is fixed; `output_ids` grows. `prefill_pos` tracks how much of
    the prompt has been processed, which is what makes chunked prefill
    expressible: a request can be partway through its prompt and still yield the
    step back to the scheduler.
    """

    request_id: str
    prompt_ids: list[int]
    max_tokens: int = 64
    arrival_time: float = 0.0
    ignore_eos: bool = False
    """
    Run to `max_tokens` regardless of EOS. BENCHMARK CONTROL, never a serving
    default.

    docs/BENCHMARK_METHODOLOGY.md §4 requires output length to be CONTROLLED
    rather than model-determined, or the workload is not reproducible across
    configurations — a scheduling change that alters which token is sampled also
    alters how much work each request represents, and the comparison stops being
    about scheduling.

    This is not hypothetical. Job 11599377 asked for 64 tokens and got a mean of
    12 (max 55): the model emitted EOS early, so the benchmark was mostly
    measuring prefill, and any decode-throughput reading from it described a
    workload nobody chose.
    """

    sampling: SamplingParams = GREEDY
    export_kv_s: float | None = None
    """
    P/D prefill side: when this request finishes, HOLD its KV blocks under a
    lease of this many seconds instead of freeing them, so a decode server can
    pull them. None (the default) is the ordinary free-on-finish path.
    """
    lease_id: str | None = None
    kv_source: Any = None
    """P/D decode side: connector payload to inject as this request's prompt KV."""
    on_injected: Callable[[Request], None] | None = None
    """P/D decode side: called once the pulled KV is in place (time to release the lease)."""
    session_id: str | None = None
    """Phase 3: the agent session this call belongs to. Its KV may be retained
    across the tool wait that follows (serving/scheduler/retention.py)."""
    session_returns: bool = False
    """The client says this session will send another turn (it ended on a tool
    call). Without it a finished session request is ordinary DROP."""
    expected_wait_s: float | None = None
    """Optional client hint: how long the tool will take."""
    tool: str | None = None
    """Optional tool name; the wait predictor keeps a history per tool."""
    resume_history_blocks: int = 0
    state: RequestState = RequestState.WAITING
    blocks: SequenceBlocks | None = None
    output_ids: list[int] = field(default_factory=list)
    prefill_pos: int = 0                       # prompt tokens processed so far
    cached_blocks: int = 0                     # reused from the prefix cache (Phase 4)
    error: str | None = None

    # -- images (docs/vlm/) ---------------------------------------------------

    images: list[RequestImage] | None = None
    """
    The distinct images this request's prompt refers to, or None for a text
    request. `prompt_ids` then holds VIRTUAL IDS (negative integers) at every
    image position (serving/multimodal/virtual_ids.py). Everything that keys on
    token ids — the prefix cache, retention, `resume_tokens` — works on them
    unchanged, and is thereby keyed on image content.
    """
    on_need_pixels: Callable[[Request, RequestImage], None] | None = None
    """Called when an image must be encoded but came without pixels; answer with
    `Scheduler.provide_pixels` (see encode_stage.py, "pixels may arrive late")."""
    image_vectors: dict[int, Any] | None = None
    """image hash -> vectors, for batch assembly. Set when the request leaves
    the encode stage; holds no entry for a lazily skipped image."""
    mm: ImageTimings | None = None

    # -- per-request stamps (time.perf_counter; 0.0 = not reached) -----------

    admitted_at: float = 0.0
    """First admission to the running batch."""
    first_token_at: float = 0.0
    finished_at: float = 0.0
    prefix_cached_tokens: int = 0
    """Prompt tokens served from the prefix cache at the FIRST admission."""

    # -- preemption state (Phase 3) -----------------------------------------

    arrival_seq: int = 0
    """
    Monotonic admission-order stamp, assigned by `Scheduler.add_request`.

    Victim selection is LIFO, so it needs a total order on "newness".
    `arrival_time` is a float supplied by the caller and defaults to 0.0 for
    every request in most tests — ordering by it would make victim selection
    depend on sort stability, which is not an ordering at all.
    """

    preemption_count: int = 0
    """How many times this request has been preempted. Feeds the starvation guard."""

    preempted_at_step: int = 0
    """Step number of the most recent preemption; resume latency is measured from it."""

    swap_handle: SwapTicket | None = None
    """Host-resident KV while SWAPPED. None on every other path."""

    resume_tokens: list[int] | None = None
    """
    Under RECOMPUTE, the token sequence to re-prefill: `prompt_ids +
    output_ids`. None until the first recompute-preemption, at which point it
    REPLACES `prompt_ids` as the prefill source (see `prefill_ids`).

    `prompt_ids` and `output_ids` are never rewritten. The request's reported
    output must be exactly what a client would have received without
    preemption, and folding generated tokens into the prompt would make the
    two indistinguishable — which is how a preemption bug becomes unfindable.
    """

    # Set by the scheduler; the transport layer awaits on these.
    on_token: Callable[[int], None] | None = None
    on_finish: Callable[[Request], None] | None = None

    @property
    def prefill_ids(self) -> list[int]:
        """
        The tokens prefill walks. `prompt_ids` normally; `prompt + generated` for
        a request resumed under RECOMPUTE.
        """
        return self.resume_tokens if self.resume_tokens is not None else self.prompt_ids

    @property
    def prompt_len(self) -> int:
        return len(self.prefill_ids)

    @property
    def original_prompt_len(self) -> int:
        """Length of what the client actually sent. Unaffected by preemption."""
        return len(self.prompt_ids)

    @property
    def prefill_done(self) -> bool:
        return self.prefill_pos >= self.prompt_len

    @property
    def total_len(self) -> int:
        """Tokens of KV this request needs once fully processed so far."""
        return self.prefill_pos + len(self.output_ids)

    def is_terminal(self) -> bool:
        return self.state in (RequestState.FINISHED, RequestState.CANCELLED, RequestState.FAILED)


@dataclass
class SchedulerConfig:
    max_batch_size: int = 32
    max_prefill_tokens: int = 512
    """
    Cap on prompt tokens processed in ONE step, across the whole batch.

    Two jobs, and the second is the one people miss:

    1. Latency. A 2000-token prefill run as a single unit stalls every decoding
       sequence in the batch for its full duration — one unrelated request
       causes a visible ITL spike for every concurrent user.

    2. Concurrency. The scheduler runs as a cooperative asyncio task, so the
       event loop is only responsive if a STEP IS SHORT. This cap is what bounds
       step duration. The throughput feature and the concurrency model are the
       same mechanism.

    Phase 2 shipped this as a bare cap. Phase 4 turns it into a scheduling
    feature — see `max_batch_tokens`, `chunk_to_block_boundary` and
    `max_prefills_per_step` below.
    """
    max_waiting: int = 1024
    """Queue depth beyond which new requests are SHED rather than queued."""
    stop_ids: frozenset[int] = frozenset(EOS_IDS)
    """Token ids that end a request (unless it set `ignore_eos`). Per model:
    Llama 3 by default, the model profile's ids otherwise."""
    max_injecting_host_bytes: int = 16 << 30
    """Host memory that queued host-staged P/D payloads may hold before new
    transfers are shed. A request count is the wrong unit here: one 6k-token
    8B payload is ~0.8 GB, so 1024 of them is far past any node's RAM (job
    17129719 was OOM-killed at 180 GB)."""

    # -- chunked prefill as a SCHEDULING feature (Phase 4) -------------------

    max_batch_tokens: int | None = None
    """
    Cap on TOTAL tokens in one step — prefill chunks plus decodes together.

    `max_prefill_tokens` alone bounds only the prefill half, so a step could
    carry `max_prefill_tokens` prompt tokens on top of `max_batch_size` decodes
    and the "bounded step duration" argument (ARCHITECTURE.md §5.1) would only
    hold for one of the two terms. Since step duration is what keeps the
    cooperative event loop responsive, the bound has to cover the whole batch.

    Decodes are charged against this budget FIRST and are never refused: they
    are one token each and already hold memory, and dropping one to make room
    for a prefill chunk converts a throughput decision into an ITL spike for a
    user who did nothing wrong. Prefill takes what is left, capped additionally
    by `max_prefill_tokens`.

    `None` means `max_prefill_tokens + max_batch_size` — the smallest budget
    that can never starve the decode half.
    """

    chunk_to_block_boundary: bool = True
    """
    Round a non-final prefill chunk DOWN to a block boundary.

    A CHUNK BOUNDARY AND A CACHE-HIT BOUNDARY ARE DIFFERENT THINGS and must not
    be conflated. The cache-hit boundary is a property of the prompt's content:
    where this prompt stops agreeing with something already cached, always a
    whole number of blocks. The chunk boundary is a property of the step budget:
    how much prefill compute fits in one forward pass, and it moves with batch
    composition. Neither constrains the other, and `prefill_pos` is the only
    thing both of them write.

    Aligning chunks to blocks does not make them the same thing; it makes the
    INTERACTION cheap. Every intermediate `prefill_pos` then names a whole
    number of complete blocks, so a chunk boundary is a legal publication point
    for the cache and a long prompt becomes reusable while it is still being
    prefilled rather than only at the end. With a ragged chunk the trailing
    partial block simply is not published — correct, just less useful, which is
    exactly why this is a default and not an invariant.
    """

    max_prefills_per_step: int = 0
    """
    Cap on how many DISTINCT requests may contribute a prefill chunk to one
    step. 0 = unlimited.

    The token budget alone does not bound assembly cost or the tail of the
    step's critical path: sixteen requests contributing 32 tokens each cost the
    same tokens as one contributing 512 but produce a far more ragged batch. A
    low cap also keeps prefill work concentrated, which finishes individual
    prompts sooner and gets their blocks into the prefix cache earlier.
    """

    static_batching: bool = False
    """
    BASELINE B2, not a feature. Admit a batch, run it to completion, admit the
    next — the thing continuous batching is measured against.

    Implemented as a one-line change to admission (see `_admit`) precisely so the
    comparison is honest: the kernels, the paged memory manager, the HTTP stack,
    the tokenizer and the model are all held constant, and the ONLY difference
    between the two configurations is WHEN a request is allowed to join. Any
    goodput delta is therefore attributable to scheduling and to nothing else.

    A separate static-batching server would have been easier to write and
    worthless to compare against, because every other difference would confound
    the result (docs/BENCHMARK_METHODOLOGY.md §6, B2).

    The waste this exposes: under skewed output lengths a finished sequence's
    slot stays occupied until the LONGEST sequence in its batch finishes. That
    idle-slot time is what continuous batching reclaims, and it is why the
    comparison should be reported as slot occupancy as well as throughput.
    """

    # -- preemption (Phase 3) -----------------------------------------------

    enable_preemption: bool = True
    """
    Off turns block exhaustion back into a loud `AllocationError` from
    `SequenceBlocks.append`. Useful for exactly one thing: proving a test rig
    genuinely reaches exhaustion before asserting that preemption handled it.
    A forced-pressure test that never actually forces pressure is the failure
    mode this flag exists to rule out.
    """

    preemption_policy: PreemptionPolicy = PreemptionPolicy.RECOMPUTE
    """
    RECOMPUTE or SWAP (docs/ARCHITECTURE.md §5.2). Both are implemented; the
    head-to-head under forced pressure is the Phase 3 deliverable, so neither is
    "the real one" and both are gated independently — a bug in one must not be
    masked by the other being the default (R3).
    """

    starvation_k: int = 3
    """
    Preemption count past which a sequence is DEPRIORITISED as a victim.

    Deprioritised, not excluded. The exclusion version deadlocks when every
    running sequence reaches K (R40); see `preemption.select_victim`.
    """

    queue_order: str = "fcfs"
    """
    How the waiting queue is ordered before admission (Phase 3).

      fcfs          by call arrival (every earlier phase).
      session_fcfs  by the SESSION's first arrival: program-level FCFS
                    (Continuum). A long agent session's 8th turn no longer
                    queues behind sessions that started after it.
      session_las   least attained service first, by tokens the session has
                    already been served (Autellix's PLAS): short programs are
                    not stuck behind long ones.

    Requests without a session id behave as one-call sessions in both.
    """

    # -- images (docs/vlm/) ---------------------------------------------------

    max_encode_tiles_per_step: int = 0
    """
    Cap on image tiles the vision encoder may process in ONE step. 0 = no cap.

    The encoder's version of `max_prefill_tokens`: encoder work runs before the
    forward pass of the same step, so an uncapped 17-tile image stalls every
    decoding request for the whole encode. A cap of 4 spreads it over five
    steps with a forward pass between slices.
    """

    max_encode_ahead_tokens: int = 0
    """
    Bound on how far the encoder may run AHEAD of the language model, counted in
    image tokens (rows of encoded vectors). 0 = no bound.

    An encoded image sits on the device from the moment the encoder finishes
    until its request's prefill has run. Admission to prefill is limited by KV
    blocks; the encoder is not, so under overload it keeps encoding for requests
    that then wait in the queue holding their vectors. With `max_waiting`
    requests queued that is several GiB nobody reserved, and the replica dies
    with an out-of-memory error inside the encoder (docs/vlm/FINDINGS.md
    V-036). With a bound, the encoder does not START work for another request
    while requests that have not reached prefill already hold this many image
    tokens. Work already started for a request always continues, so a request
    larger than the bound still completes.
    """

    lazy_image_encode: bool = False
    """
    Look the prefix cache up BEFORE encoding. If cached KV already covers every
    position of an image, skip the encoder for it. Should that KV be evicted
    before the request is admitted (or after a recompute preemption), the
    request goes back through the encode queue.
    """

    slow_step_ms: float = 250.0
    """Steps at least this long are kept, with their contents, in `slow_steps`."""

    swap_space_bytes: int | None = None
    """
    Cap on pinned host memory held by swapped-out sequences. None = unbounded.
    On exhaustion, SWAP degrades to RECOMPUTE for that victim and the event is
    counted — an uncounted degradation would silently change which policy a
    head-to-head benchmark is actually measuring.
    """


@dataclass
class StepStats:
    """Per-step telemetry. Cheap, and the only way to see what the scheduler did."""

    step: int = 0
    n_running: int = 0
    n_waiting: int = 0
    n_prefill: int = 0
    n_decode: int = 0
    tokens_in_batch: int = 0
    admitted: int = 0
    retired: int = 0
    blocks_free: int = 0
    blocks_used: int = 0
    preempted: int = 0
    resumed: int = 0
    n_swapped: int = 0
    n_encoding: int = 0
    tiles_encoded: int = 0

    # -- prefix cache (Phase 4) ---------------------------------------------
    blocks_reused: int = 0
    """Blocks served from the prefix cache to requests admitted THIS step."""
    blocks_required: int = 0
    """Blocks those same requests would have needed with no cache. The
    denominator of the block-granularity hit rate (methodology §7)."""
    prefill_tokens_saved: int = 0
    """Prompt tokens that did not have to be prefilled. The TTFT claim, in the
    only unit that supports it."""


@dataclass
class KVLease:
    """Blocks a finished P/D prefill request still holds for a decode server to pull."""

    lease_id: str
    request_id: str
    blocks: SequenceBlocks
    num_tokens: int
    expires_at: float


class Scheduler:
    """
    Owns the waiting queue, the running batch, and the memory that backs it.

    Single-threaded by design. One scheduler, one allocator, one CUDA stream,
    one event loop — the engine has no thread safety anywhere (no locks in
    `engine/server.py` or `engine/scheduler.py`), and adding one here would
    imply a concurrency model this system does not have.
    """

    def __init__(
        self,
        model,
        backend,
        allocator: BlockAllocator,
        config: SchedulerConfig | None = None,
        prefix_cache: RadixCache | None = None,
        executor=None,
        retention=None,
        image_cache: ImageCache | None = None,
    ):
        # The executor owns everything physical (Phase 0.2). `model`/`backend`
        # are accepted for the uniprocess case and kept reachable as
        # properties, so existing callers and tests construct a scheduler
        # exactly as before.
        if executor is None:
            from serving.executor.uniproc import UniprocExecutor

            executor = UniprocExecutor(model, backend)
        self.executor = executor
        self.allocator = allocator
        self.config = config or SchedulerConfig()

        self.prefix_cache = prefix_cache
        # Phase 3 session KV retention. Accepts a RetentionConfig (built here) or
        # None. The manager only stores a reference to this scheduler at
        # construction, so building it before the remaining attributes is safe.
        if retention is not None:
            from serving.scheduler.retention import RetentionManager

            retention = RetentionManager(self, retention)
        self.retention = retention
        self.slow_steps: collections.deque = collections.deque(maxlen=256)
        self.slow_step_count = 0
        self._session_first: dict[str, int] = {}
        self._session_service: dict[str, int] = {}
        """
        Phase 4 radix prefix cache, or None.

        OPTIONAL, and the A/B switch for R6. `None` (or a cache constructed with
        `enabled=False`) leaves every path in this file behaving exactly as it
        did in Phase 3, which is what makes "bit-identical greedy output with
        cache on vs off" a comparison of one flag rather than of two systems.
        """

        # Image path. A scheduler built without a cache gets a disabled one
        # (budget 0): every lookup is a miss and each request encodes its own
        # images. `encoding` stays empty on a text-only server, and every hook
        # below is behind a check of it or of `req.images`.
        self.image_cache = image_cache if image_cache is not None else ImageCache(0)
        self.encoding: list[Request] = []
        self.encode_stage = EncodeStage(self)

        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.swapped: list[Request] = []
        """
        Preempted under SWAP: no GPU blocks, KV on the host, waiting for room.

        A THIRD queue rather than a flag on `waiting`, because the two are
        readmitted by different mechanisms. A waiting request needs blocks for
        its first prefill chunk and then computes its KV; a swapped request needs
        blocks for its ENTIRE history at once and then copies its KV back. Sizing
        one admission check to cover both would make it wrong for both.
        """

        self._seq_ids = itertools.count()
        self._arrivals = itertools.count()
        self.step_count = 0
        self.last_stats = StepStats()

        self.preemption = PreemptionStats()
        self._swap: SwapLedger | None = None

        # Block ops issued since the last executed plan, in issue order. Drained
        # into the next SchedulerOutput — see serving/scheduler/output.py for
        # why order is the whole correctness argument.
        self._pending_ops: list[BlockOp] = []
        # (swap key, request) pairs resumed this step, so the executor's
        # measured swap-in time can be attributed after it runs.
        self._pending_resumes: list[tuple[int, int]] = []
        self.last_output: SchedulerOutput | None = None

        # P/D (Phase 1B). Prefill side: finished requests' KV held for a pull.
        # Decode side: prefilled requests waiting for blocks to land in.
        self.leases: dict[str, KVLease] = {}
        self.lease_stats = {"granted": 0, "released": 0, "expired": 0}
        self.injecting: list[Request] = []
        self.injected_this_step: list[Request] = []
        self.clock: Callable[[], float] = time.monotonic

        # Cache accounting for the step currently being assembled. Reset by
        # `step()`; written by `_reuse_cached_prefix` via `_admit`, which is also
        # called directly by tests and so cannot take a StepStats argument.
        self._admit_blocks_reused = 0
        self._admit_blocks_required = 0
        self._admit_tokens_saved = 0

    # -- admission ----------------------------------------------------------

    # -- physical handles (delegated to the executor) ------------------------

    @property
    def model(self):
        return self.executor.model

    @model.setter
    def model(self, value) -> None:
        self.executor.model = value

    @property
    def backend(self):
        return self.executor.backend

    def add_request(self, req: Request) -> bool:
        """
        Enqueue a request. Returns False if it was SHED.

        Shedding is a real answer, not a failure. Under overload a system that
        queues without bound converts a throughput problem into an unbounded
        latency problem, and every request ends up violating its SLO instead of
        some requests succeeding. Better to reject early and say so.
        """
        if len(self.waiting) + len(self.encoding) >= self.config.max_waiting:
            req.state = RequestState.FAILED
            req.error = (
                f"queue full ({self.config.max_waiting}); "
                "shed rather than queued unboundedly"
            )
            return False
        # Stamped here, not at admission: "last arrived" must mean what a client
        # would call it. A request that queues behind a long prefill and is
        # admitted later is still the older request.
        req.arrival_seq = next(self._arrivals)
        if req.session_id is not None:
            self._session_first.setdefault(req.session_id, req.arrival_seq)
        if self.retention is not None:
            self.retention.on_arrival(req)
        if req.images is not None:
            return self._add_image_request(req)
        self.waiting.append(req)
        return True

    def _add_image_request(self, req: Request) -> bool:
        """
        A request with images enters the encode stage instead of the waiting
        queue (it joins that once its vectors exist).

        Raises `ValueError` for a request this server cannot run at all: an
        executor that cannot splice image vectors (tensor-parallel and
        prefill/decode-split are out of scope), or virtual ids that do not match
        `Request.images`. Those are caller errors, not load, so they are not
        reported as shedding.
        """
        if not getattr(self.executor, "supports_images", False):
            raise ValueError(
                f"{type(self.executor).__name__} cannot serve image requests "
                "(tensor parallelism and prefill/decode disaggregation do not "
                "support images)")
        if not req.images:
            req.images = None               # no images after all: a text request
            self.waiting.append(req)
            return True
        if req.mm is None:
            req.mm = ImageTimings()
        self.encode_stage.validate(req)
        self.encode_stage.enter(req)
        return True

    def provide_pixels(self, request_id: str, key: int, pixel_values) -> bool:
        """Late pixels for an image of a request in ENCODING (encode_stage.py)."""
        return self.encode_stage.provide_pixels(request_id, key, pixel_values)

    def fail_request(self, request_id: str, message: str) -> bool:
        """Fail a request that is still in the encode stage (for example its
        image could not be preprocessed). Retired at the next step."""
        req = self.encode_stage._by_id.get(request_id)
        if req is None or req.is_terminal():
            return False
        self.encode_stage.fail(req, message)
        return True

    def _can_admit(self, req: Request) -> bool:
        """
        Would this request fit, leaving the watermark intact?

        Uses `can_allocate` (watermark-respecting), NOT `allocate`. Admission is
        exactly the decision the watermark exists to gate: it must leave enough
        headroom for every already-running sequence to take its next step.

        CACHE-AWARE SIZING (Phase 4). A request whose first blocks are already
        resident does not need them allocated, so sizing admission against the
        raw prompt length would refuse requests the cache makes nearly free —
        the pathological case being a queue of identical prompts, every one of
        which is cheap and every one of which looks expensive. The probe is
        `match()`, which increfs nothing: a probe that took references would
        have to unwind them on the common path where admission then declines,
        and refcount unwinding on an error path is exactly the code that gets
        skipped once and corrupts memory silently.

        The probe is advisory, and deliberately so. Between here and
        `_reuse_cached_prefix` the eviction below may drop some of the very
        blocks just matched (they have no users yet, so they are legal victims),
        in which case the real acquire matches fewer and needs more. That is a
        sizing miss, not a correctness hole — `_reuse_cached_prefix` re-checks
        against what it actually got.
        """
        bs = self.allocator.block_size
        cached_tokens = 0
        if self.prefix_cache is not None and self.prefix_cache.enabled:
            cached_tokens = self.prefix_cache.match(req.prefill_ids).n_tokens

        remaining = req.prompt_len - cached_tokens
        first_chunk = min(remaining, self.config.max_prefill_tokens)
        blocks_needed = (first_chunk + bs - 1) // bs

        # THE RUNNING SET'S NEXT STEP IS COUNTED EXPLICITLY, not left to the
        # watermark (Phase 3). Once preemption exists, an admission rule that
        # ignores the batch it is joining LIVELOCKS: admit until the pool is
        # full, trigger preemption, evict the newest — which is the request just
        # admitted — requeue it at the front, admit it again next step, forever.
        # No forward pass ever runs and no metric says why. The watermark is a
        # static reservation and cannot express "this specific batch is one step
        # from a page boundary"; `blocks_needed_for_step()` can, and it is exact.
        need = blocks_needed + self.blocks_needed_for_step()

        if self.allocator.can_allocate(need):
            return True
        # The pool may be full of blocks the CACHE is holding and nobody is
        # using. Those are reclaimable without preempting anyone, and reclaiming
        # them is strictly better than refusing admission.
        if self.prefix_cache is not None:
            return self.prefix_cache.reserve(need)
        return False

    def _admit(self) -> int:
        """Move requests from waiting to running while they fit. FIFO — no priority yet."""
        # STATIC BATCHING (B2): a batch runs to completion before the next is
        # admitted. One condition, one baseline.
        if self.config.static_batching and self.running:
            return 0

        # SWAPPED SEQUENCES OUTRANK NEW ARRIVALS. A swapped request has already
        # been paid for in prefill compute and is holding host memory; letting a
        # stream of new admissions consume the room it is waiting for turns
        # preemption into a one-way door. `_resume_swapped` already ran this
        # step and took what it could, so anything still parked did not fit —
        # and admitting on top of that would only make it fit less.
        if self.swapped:
            return 0

        order = self.config.queue_order
        if order != "fcfs" and len(self.waiting) > 1:
            self.waiting.sort(key=self._queue_key)

        admitted = 0
        while self.waiting and len(self.running) < self.config.max_batch_size:
            req = self.waiting[0]

            if req.state == RequestState.CANCELLED:
                self.waiting.pop(0)
                self._retire(req)
                continue

            if not self._can_admit(req):
                # Head-of-line blocking, and it is deliberate. Skipping ahead to a
                # smaller request would starve large ones indefinitely under load.
                # Fairness beats utilisation here; revisit with priorities later.
                break

            self.waiting.pop(0)
            req.blocks = SequenceBlocks(self.allocator, seq_id=next(self._seq_ids))
            self._reuse_cached_prefix(req)
            if req.images is not None and not self.encode_stage.covered(req):
                # LAZY MODE ONLY. The encoder was skipped for an image because
                # cached KV covered its positions, and that KV is no longer
                # (all) there. Checked AFTER the acquire, against what was
                # actually obtained, for the reason `_can_admit` gives: the
                # probe is advisory. Undo the admission and encode the image.
                self._send_back_to_encoding(req)
                continue
            if not req.admitted_at:
                req.admitted_at = time.perf_counter()
                req.prefix_cached_tokens = req.prefill_pos
            if self.retention is not None:
                # After the request holds its own references on the history:
                # only now may a pin let go of them.
                self.retention.on_admitted(req)
            req.state = RequestState.PREFILL
            self.running.append(req)
            admitted += 1
        return admitted

    def _send_back_to_encoding(self, req: Request) -> None:
        covered = req.prefill_pos
        self._admit_blocks_reused -= req.cached_blocks
        self._admit_tokens_saved -= covered
        bs = self.allocator.block_size
        self._admit_blocks_required -= (req.prompt_len + bs - 1) // bs
        req.blocks.free()                   # drops the references the acquire took
        req.blocks = None
        req.prefill_pos = 0
        req.cached_blocks = 0
        self.encode_stage.requeue(req, covered)

    def _queue_key(self, req: Request) -> tuple:
        sid = req.session_id
        if self.config.queue_order == "session_fcfs":
            first = self._session_first.get(sid, req.arrival_seq) if sid else req.arrival_seq
            return (first, req.arrival_seq)
        if self.config.queue_order == "session_las":
            served = self._session_service.get(sid, 0) if sid else 0
            return (served, req.arrival_seq)
        raise ValueError(f"unknown queue_order {self.config.queue_order!r}")

    def _reuse_cached_prefix(self, req: Request) -> None:
        """
        THE PHASE 4 SEAM. Match this request against the radix cache, take
        references on whatever matched, and advance `prefill_pos` past it so the
        forward pass computes only the remainder.

        This is docs/ARCHITECTURE.md §9.1 steps 2–4, and the ordering is the
        whole safety argument:

          1. `acquire()` walks the trie and increfs the matched blocks. From
             that instant the blocks are pinned — eviction sees `users > 0` and
             refuses. Doing it in the other order (size first, take references
             later) leaves a window in which the blocks being sized against can
             be evicted.
          2. `attach_prefix()` installs them at the FRONT of the block table and
             sets `num_tokens` to exactly `n_matched_blocks * block_size`.
          3. `prefill_pos` moves to the same number. Prefill then starts at a
             block boundary, `positions` are absolute (`arange(64, 100)` in the
             §9.1 walkthrough), and attention covers reused and recomputed KV
             alike — the kernel cannot tell which was which.

        `prefill_ids`, not `prompt_ids`: a request resumed under RECOMPUTE
        re-prefills its prompt AND its generated tokens, and its own prefix
        blocks are usually still resident. That is §9.2 step 5 — recompute is
        cheaper than the naive analysis says precisely because this lookup runs
        as a published claim path too, with no special case.

        The match is always a whole number of blocks. A prompt sharing 70 tokens
        at `block_size=16` gets FOUR blocks (64 tokens), not four-and-a-bit: the
        straddling block is recomputed. That truncation lives in
        `RadixCache.match` and is the single thing R6 is about.
        """
        req.cached_blocks = 0
        cache = self.prefix_cache
        if cache is None or not cache.enabled or req.blocks is None:
            return

        res = cache.acquire(req.prefill_ids)
        self._admit_blocks_reused += len(res.block_ids)
        self._admit_blocks_required += res.blocks_required
        self._admit_tokens_saved += res.n_tokens
        if not res.block_ids:
            return

        attach_prefix(req.blocks, res.block_ids, res.n_tokens)
        req.prefill_pos = res.n_tokens
        req.cached_blocks = len(res.block_ids)

        # The sizing done in `_can_admit` may have been against a different
        # match (see its docstring). Re-reserve against what was actually
        # obtained, without the watermark: this request is now admitted, and the
        # watermark exists to stop admission, not to starve a sequence that has
        # already taken references.
        bs = self.allocator.block_size
        remaining = min(req.prompt_len - req.prefill_pos, self.config.max_prefill_tokens)
        cache.reserve((remaining + bs - 1) // bs, watermark=False)

    # -- the step -----------------------------------------------------------

    def _select_batch(self) -> tuple[list[Request], list[int]]:
        """
        Choose what runs this step, and how many tokens each contributes.

        Decodes are taken first and unconditionally: they are one token each,
        they are already holding memory, and letting a large prefill crowd them
        out is how ITL spikes happen. Prefill chunks then fill whatever remains
        of the token budget.

        CHUNKED PREFILL AS A SCHEDULING FEATURE (Phase 4)
        -------------------------------------------------
        Phase 2 shipped a bare per-step prefill cap, which bounded step duration
        and nothing else. Three things make it a policy rather than a limit:

        1. **One budget over the whole batch.** Decodes are charged first
           (`max_batch_tokens`), so the bound that keeps the cooperative event
           loop responsive covers the mixed batch that actually runs, not just
           its prefill half (ARCHITECTURE.md §5.1).
        2. **Chunks land on block boundaries.** See `chunk_to_block_boundary` —
           this is where the chunk boundary meets the cache-hit boundary, and
           the point is that they remain DIFFERENT THINGS. `prefill_pos` is the
           only state both write: the cache sets it once, at admission, to a
           block multiple; chunking advances it, also by block multiples until
           the final ragged chunk. Because both only ever leave it block-
           aligned mid-prompt, every intermediate publication into the trie
           covers whole blocks. Conflating them — treating "cached up to here"
           as "already chunked to here", or resetting `prefill_pos` per chunk —
           produces a prompt prefilled from the wrong offset, which is fluent
           and wrong.
        3. **A cap on concurrent prefills** (`max_prefills_per_step`), because
           the token budget alone does not bound batch raggedness.

        A request whose entire prompt came from the cache is impossible here:
        `RadixCache.match` never returns the whole prompt, so `remaining >= 1`
        always and no admitted request can sit in the batch contributing zero
        tokens.
        """
        cfg = self.config
        bs = self.allocator.block_size
        batch: list[Request] = []
        query_lens: list[int] = []

        total_budget = cfg.max_batch_tokens
        if total_budget is None:
            total_budget = cfg.max_prefill_tokens + cfg.max_batch_size

        for req in self.running:
            if req.is_terminal() or not req.prefill_done:
                continue
            batch.append(req)
            query_lens.append(1)

        # Decodes are never refused, so they may exhaust the budget outright;
        # prefill then simply waits a step. That asymmetry is the policy.
        budget = min(cfg.max_prefill_tokens, max(0, total_budget - len(batch)))
        n_prefills = 0

        for req in self.running:
            if req.is_terminal() or req.prefill_done or budget <= 0:
                continue
            if cfg.max_prefills_per_step and n_prefills >= cfg.max_prefills_per_step:
                break
            remaining = req.prompt_len - req.prefill_pos
            chunk = min(remaining, budget)

            if chunk < remaining and cfg.chunk_to_block_boundary:
                # Round DOWN to a block boundary — never up, which would exceed
                # the budget the bound depends on. Falls back to the ragged
                # chunk when rounding down would leave nothing to do, since
                # scheduling zero tokens is worse than a misaligned chunk.
                end = req.prefill_pos + chunk
                aligned = (end // bs) * bs
                if aligned > req.prefill_pos:
                    chunk = aligned - req.prefill_pos

            if chunk <= 0:
                continue
            batch.append(req)
            query_lens.append(chunk)
            budget -= chunk
            n_prefills += 1

        return batch, query_lens

    def step(self) -> StepStats:
        """
        One scheduler iteration: retire, resume, admit, PREEMPT, select, forward,
        sample, update.

        Ordering matters, and every position here is load-bearing:

        * **Retire first.** Retiring frees blocks that resume and admission can
          then use in the same step. The other order makes the pool look fuller
          than it is, so admission is needlessly conservative and throughput
          drops for no reason.
        * **Resume before admit.** A swapped sequence has already consumed
          prefill compute and is holding host memory; admitting a brand-new
          request ahead of it would make preemption a one-way door under
          sustained load.
        * **Preempt after admit, before the forward pass.** After, because
          admission is what creates the pressure and it must be measured against
          the batch that will actually run. Before, because the whole point of
          the trigger is that the forward pass is never entered with a batch the
          pool cannot fund — discovering the shortfall inside `blocks.append()`
          would mean unwinding a partially assembled batch.
        """
        self.step_count += 1
        stats = StepStats(step=self.step_count)
        t_start = time.perf_counter()
        gc0 = _GC_PAUSE[0]
        mem0 = self._reserved_bytes()

        self._admit_blocks_reused = 0
        self._admit_blocks_required = 0
        self._admit_tokens_saved = 0

        self._expire_leases()
        stats.retired = self._retire_finished()
        if self.encoding:
            stats.tiles_encoded = self.encode_stage.before_admit()
        stats.resumed = self._resume_swapped()
        stats.resumed += self._admit_prefilled()
        if self.retention is not None:
            self.retention.tick()
            self.retention.before_admit()
        stats.admitted = self._admit()
        stats.preempted = self._preempt_if_needed()

        stats.blocks_reused = self._admit_blocks_reused
        stats.blocks_required = self._admit_blocks_required
        stats.prefill_tokens_saved = self._admit_tokens_saved

        batch, query_lens = self._select_batch()

        scheduled: list[ScheduledSeq] = []
        has_embeds = False
        for req, q in zip(batch, query_lens, strict=True):
            new_ids = self._tokens_for(req, q)
            # Grow the block table BEFORE assembly: build_batch_meta reads kv_len
            # and the page list off the table, so it must already describe this
            # step's tokens or the KV would land outside the pages the metadata
            # names.
            req.blocks.append(q)
            seq = ScheduledSeq(blocks=req.blocks, new_token_ids=new_ids)
            if req.images is not None and not req.prefill_done:
                # A prefill chunk of an image request: its virtual ids need the
                # image vectors. Decode steps feed generated (real) tokens and
                # stay on the text path.
                seq.embed_sources = req.image_vectors
                has_embeds = True
            scheduled.append(seq)

        # THE BOUNDARY (Phase 0.2). Everything above decided; everything the
        # GPU does happens inside `execute`, in the order the plan states.
        out = SchedulerOutput(
            step=self.step_count,
            page_size=self.allocator.block_size,
            seqs=scheduled,
            request_ids=[r.request_id for r in batch],
            ops=self._pending_ops,
            sampling=[r.sampling for r in batch],
            token_index=[len(r.output_ids) for r in batch],
            has_embeds=has_embeds,
        )
        self._pending_ops = []
        self.last_output = out
        t_exec = time.perf_counter()
        result = self.executor.execute(out)
        t_done = time.perf_counter()
        self._account_ops(result)
        if result.encoded:
            self.encode_stage.on_encoded(result)
        self._trace_step(out, result, query_lens, t_start, t_exec, t_done,
                         gc_ms=(_GC_PAUSE[0] - gc0) * 1e3,
                         reserved_delta=self._reserved_bytes() - mem0)
        for req in self.injected_this_step:
            if req.on_injected is not None:
                req.on_injected(req)

        if not batch:
            stats.n_waiting = len(self.waiting)
            stats.n_encoding = len(self.encoding)
            stats.n_swapped = len(self.swapped)
            stats.blocks_free = self.allocator.num_free
            self.last_stats = stats
            return stats

        for req, q, tok in zip(batch, query_lens, result.next_token_ids, strict=True):
            self._apply(req, q, int(tok))

        stats.n_running = len(self.running)
        stats.n_waiting = len(self.waiting)
        stats.n_swapped = len(self.swapped)
        stats.n_encoding = len(self.encoding)
        stats.n_prefill = sum(1 for q in query_lens if q > 1)
        stats.n_decode = sum(1 for q in query_lens if q == 1)
        stats.tokens_in_batch = sum(query_lens)
        stats.blocks_free = self.allocator.num_free
        stats.blocks_used = self.allocator.num_used
        self.last_stats = stats
        return stats

    def _reserved_bytes(self) -> int:
        """CUDA caching-allocator reserved bytes (0 off CUDA). A step that grows
        it called cudaMalloc; one that shrinks it hit an allocation retry,
        which frees the cache and synchronizes."""
        dev = getattr(self.executor, "device", None)
        if dev is None or getattr(dev, "type", str(dev)) != "cuda":
            return 0
        import torch

        return torch.cuda.memory_reserved(dev)

    def _trace_step(self, out, result, query_lens, t_start, t_exec, t_done,
                    gc_ms: float = 0.0, reserved_delta: int = 0) -> None:
        """
        Keep the slowest steps with what was in them (Phase 3). The agent runs
        showed server-wide stalls of 1-3 s in about one run in four; a stall is
        one step, and this records which kind of step it was: scheduling time
        vs executor time, swap ops and their measured copy time, and the batch
        mix. Threshold: SchedulerConfig.slow_step_ms.
        """
        total_ms = (t_done - t_start) * 1e3
        if total_ms < self.config.slow_step_ms:
            return
        from serving.scheduler.output import EncodeImages, SwapIn, SwapOut

        ops = out.ops
        self.slow_steps.append({
            "step": out.step,
            "at": self.clock(),
            "total_ms": round(total_ms, 1),
            "schedule_ms": round((t_exec - t_start) * 1e3, 1),
            "execute_ms": round((t_done - t_exec) * 1e3, 1),
            "swap_out_blocks": sum(len(o.block_ids) for o in ops if isinstance(o, SwapOut)),
            "swap_in_blocks": sum(len(o.block_ids) for o in ops if isinstance(o, SwapIn)),
            "swap_out_ms": round(1e3 * sum(result.swap_out_seconds.values()), 1),
            "swap_in_ms": round(1e3 * sum(result.swap_in_seconds.values()), 1),
            "n_ops": len(ops),
            "n_prefill": sum(1 for q in query_lens if q > 1),
            "n_decode": sum(1 for q in query_lens if q == 1),
            "tokens": sum(query_lens),
            "encode_tiles": sum(o.n_tiles for o in ops if isinstance(o, EncodeImages)),
            "encode_ms": round(1e3 * sum(result.encode_seconds.values()), 1),
            "gc_ms": round(gc_ms, 1),
            "reserved_delta_mb": round(reserved_delta / 2**20, 1),
        })
        self.slow_step_count += 1

    def _account_ops(self, result: StepResult) -> None:
        """Fold the executor's measured op timings into the preemption stats."""
        for secs in result.swap_out_seconds.values():
            self.preemption.swap_out_seconds += secs
            if self._swap is not None:
                self._swap.last_swap_out_seconds = secs
        for key, steps in self._pending_resumes:
            self.preemption.record_resume(result.swap_in_seconds.get(key, 0.0), steps)
        self._pending_resumes = []

    def _tokens_for(self, req: Request, q: int) -> list[int]:
        """The token ids this request contributes to this step."""
        if not req.prefill_done:
            # `prefill_ids`, not `prompt_ids`: a request resumed under RECOMPUTE
            # re-prefills its prompt AND the tokens it already generated.
            return req.prefill_ids[req.prefill_pos:req.prefill_pos + q]
        assert q == 1, "a decoding request contributes exactly one token per step"
        # The token sampled last step. For a request that just finished prefill
        # this is its first generated token.
        return [req.output_ids[-1]]

    def _apply(self, req: Request, q: int, token_id: int) -> None:
        """
        Fold one step's result into a request.

        The subtlety: a request mid-prefill produces logits, but they are not a
        next token yet — only the chunk that COMPLETES the prompt yields one.
        Emitting a token from a partial chunk would generate text from half a
        prompt.
        """
        if not req.prefill_done:
            req.prefill_pos += q
            # Publish whatever whole blocks this chunk completed. Done at every
            # chunk boundary, not only at the end of the prompt: a long prompt
            # under chunked prefill is reusable by a concurrent request as soon
            # as its early blocks exist, and waiting for the last chunk would
            # throw that away for exactly the prompts big enough to matter.
            self._cache_insert(req)
            if not req.prefill_done:
                return                      # more prompt to go; no token yet
            req.output_ids.append(token_id)
            req.state = RequestState.DECODE
            if not req.first_token_at:
                req.first_token_at = time.perf_counter()
        else:
            req.output_ids.append(token_id)

        if req.on_token:
            req.on_token(token_id)

        hit_eos = token_id in self.config.stop_ids and not req.ignore_eos
        if hit_eos or len(req.output_ids) >= req.max_tokens:
            req.state = RequestState.FINISHED

    # -- preemption (Phase 3) -----------------------------------------------

    def blocks_needed_for_step(self) -> int:
        """
        Blocks the NEXT forward pass would have to allocate, across the running
        batch.

        Exact, not an estimate: it asks each sequence's own block table how many
        new blocks its own contribution would need, which is the same call
        `append()` will make. Per-sequence needs are independent (each grows its
        own page list), so the sum is the true requirement.

        Most steps this is 0 or 1 — a decoding sequence needs a new block only on
        the step that crosses a page boundary. Pressure is bursty precisely
        because those boundaries can align.
        """
        batch, query_lens = self._select_batch()
        return sum(
            req.blocks.blocks_needed_for(q)
            for req, q in zip(batch, query_lens, strict=True)
        )

    def _preempt_if_needed(self) -> int:
        """
        THE TRIGGER. Preempt until this step's batch fits in the free pool.

        Loop rather than a single preemption: one victim may not free enough,
        and re-deriving the requirement after each eviction is what keeps the
        check exact (removing a sequence changes both the demand and the prefill
        token budget, which changes which chunks other sequences contribute).

        Terminates. Each iteration removes one request from `self.running`, and
        the loop exits when `self.running` is empty — at which point nothing is
        holding blocks on behalf of the batch and the next step starts clean.
        """
        if not self.config.enable_preemption:
            return 0

        n = 0
        while self.running:
            need = self.blocks_needed_for_step()
            if need <= self.allocator.num_free:
                break

            # CACHE YIELDS TO RUNNING WORK (F-004). Blocks the radix cache holds
            # with no live user are reclaimable without hurting anyone, so they
            # go before any running request does. Admission already did this
            # (`_can_admit` -> `reserve`); decode growth did not, so the
            # scheduler preempted people while idle cache sat in the pool — and
            # since a victim's shared blocks stay with the cache, a preemption
            # could free nothing and the loop would preempt again. No watermark:
            # this sequence is already admitted, and the watermark gates
            # admission only.
            if self._reclaim_cache(need):
                break

            if len(self.running) == 1:
                # Nothing else holds blocks (waiting and swapped sequences hold
                # none), so the entire pool minus this one sequence is already
                # free and it STILL cannot take one step. Preempting it would
                # free the pool and change nothing: it would be readmitted and
                # arrive back here. That is a livelock, and the honest answer is
                # that the sequence outgrew the KV pool. Fail it, loudly, with
                # the number that explains it.
                self._fail_oversized(self.running[0], need)
                break

            victim = select_victim(self.running, self.config.starvation_k, self.preemption)
            if victim is None:
                # Unreachable by construction: `self.running` is non-empty and
                # terminal requests were retired at the top of the step. If it
                # ever fires, the starvation guard has become an exclusion rule
                # again and the scheduler is one step from deadlock (R40).
                raise RuntimeError(
                    f"victim selection returned None with {len(self.running)} running "
                    f"requests needing {need} blocks against {self.allocator.num_free} "
                    "free. Preemption policy must never return 'no victim' while the "
                    "batch is non-empty."
                )
            self._preempt(victim)
            n += 1
        return n

    def _reclaim_cache(self, need: int) -> bool:
        """
        Evict unused cached blocks until `need` blocks are free. Returns whether
        that succeeded. Counted, because cache evictions under decode pressure
        are a cost the preemption analysis has to see next to preemptions.
        """
        cache = self.prefix_cache
        if cache is None or not cache.enabled:
            return False
        before = cache.stats.evictions
        ok = cache.reserve(need, watermark=False)
        self.preemption.cache_blocks_reclaimed += cache.stats.evictions - before
        return ok

    def _preempt(self, req: Request) -> None:
        """Evict one victim under the configured policy."""
        req.preemption_count += 1
        req.preempted_at_step = self.step_count

        if self.config.preemption_policy == PreemptionPolicy.SWAP:
            if self._preempt_swap(req):
                self.preemption.record(PreemptionPolicy.SWAP)
                return
            # Host swap space is full. Degrading to recompute is correct — the
            # request still makes progress — but it changes which policy is
            # being measured, so it is counted rather than absorbed.
            self.preemption.swap_space_exhausted += 1

        self._preempt_recompute(req)
        self.preemption.record(PreemptionPolicy.RECOMPUTE)

    def _preempt_recompute(self, req: Request) -> None:
        """
        RECOMPUTE: free everything, requeue at the FRONT with
        `prompt + generated-so-far` as the new prompt.

        THE OFF-BY-ONE THAT WOULD PRODUCE FLUENT WRONG TEXT
        ---------------------------------------------------
        Say the prompt is `P` (length L) and the request has generated
        `t1..tk`. At the moment of preemption its KV covers `L + k - 1`
        positions: the prefill wrote `P`, then each decode step fed `t_i` and
        wrote one more, and `t_k` was SAMPLED last step but has not been fed
        yet.

        Re-prefill `P + t1..tk` — all k, including the one never fed. That
        produces KV over `L + k` positions and logits at the last of them, which
        is exactly the state the unpreempted run reaches after its next decode
        step (feed `t_k`, KV becomes `L + k`, sample `t_{k+1}`). So the token
        sampled off that final prefill chunk IS `t_{k+1}`, and `_apply` appends
        it as the next output token. Same tokens, same positions, same history.

        The two adjacent wrong answers both produce fluent output:
          * re-prefill `P + t1..t_{k-1}` (stopping at what was fed) rebuilds the
            pre-preemption KV, and the next sampled token is `t_k` AGAIN —
            duplicated in the stream;
          * re-prefill `P + t1..tk` but ALSO re-emit the prefill's sampled token
            as if it were the whole point, without noticing `_apply` already
            appends it — same duplication from the other direction.

        `output_ids` is never truncated or rewritten, so the request's reported
        output stays byte-for-byte what the client would have received. That is
        what makes the bit-identity gate meaningful rather than tautological.

        FRONT of the queue, not the back: the victim already holds prefill
        compute the system paid for, and sending it to the back invites the
        cycle where the same request is evicted every time it is readmitted.
        """
        kv_tokens = req.blocks.num_tokens if req.blocks is not None else 0

        if req.blocks is not None:
            req.blocks.free()
            req.blocks = None

        if req.output_ids:
            req.resume_tokens = list(req.prompt_ids) + list(req.output_ids)
        # If nothing was generated yet the request was mid-prefill; its prefill
        # source is unchanged and it simply restarts from token 0.

        req.prefill_pos = 0
        req.cached_blocks = 0
        req.state = RequestState.WAITING
        self.running.remove(req)
        self.waiting.insert(0, req)

        # The cost this policy defers: KV that existed, was thrown away, and
        # will be recomputed as prefill. The number the head-to-head is about.
        self.preemption.tokens_recomputed += kv_tokens

    def _preempt_swap(self, req: Request) -> bool:
        """
        SWAP: copy the victim's KV to the host, then free its GPU blocks.

        Returns False (having changed nothing) if host swap space is exhausted,
        so the caller can degrade to RECOMPUTE.

        COPY THEN FREE, NEVER THE REVERSE. The free returns physical blocks to
        the allocator, which will hand them to another sequence on the very next
        allocation — the FIFO free list delays that, but delay is not safety.
        Reading them after the free would capture whatever the new owner wrote.
        """
        ledger = self._swap_space()
        try:
            ticket = ledger.reserve(req.request_id, req.blocks)
        except SwapSpaceFull:
            return False

        self.preemption.bytes_swapped_out += ticket.nbytes
        # Recorded BEFORE the free, replayed before this step's forward pass:
        # the copy reads the victim's KV even if these blocks are reallocated
        # later in this step (output.py, "the ordering rule").
        self._pending_ops.append(SwapOut(ticket.key, tuple(req.blocks.block_ids)))

        req.blocks.free()
        req.blocks = None
        req.swap_handle = ticket
        req.state = RequestState.SWAPPED
        self.running.remove(req)
        self.swapped.append(req)
        return True

    def _swap_space(self) -> SwapLedger:
        """Built lazily: a RECOMPUTE-only scheduler never touches host memory."""
        if self._swap is None:
            self._swap = SwapLedger(
                self.executor.swap_block_bytes(), max_bytes=self.config.swap_space_bytes
            )
        return self._swap

    def _release_swap(self, ticket: SwapTicket) -> None:
        if self._swap is not None and self._swap.release(ticket):
            self._pending_ops.append(ReleaseSwap(ticket.key))

    def _resume_swapped(self) -> int:
        """
        Copy swapped sequences back in and return them to the running batch.

        Oldest-arrived first — the mirror of LIFO eviction. Taken together the
        two rules say the same thing: the longer a request has been in the
        system, the more its progress is protected.

        HEAD-OF-LINE ON PURPOSE. If the oldest swapped sequence does not fit,
        the loop stops rather than resuming a smaller one behind it. Skipping
        ahead would let a stream of short sequences keep a long one parked
        indefinitely — the swap-side version of the starvation the LIFO rule
        exists to prevent.

        The room test is deliberately stricter than plain `can_allocate`: a
        resumed sequence needs its whole history back at once AND must be
        steppable immediately, so resuming into space that the next step's
        growth already claims would just preempt it again. That thrash is not a
        deadlock, but it is unbounded wasted PCIe traffic.
        """
        if not self.swapped:
            return 0

        n = 0
        for req in sorted(self.swapped, key=lambda r: r.arrival_seq):
            if req.is_terminal():
                self._drop_swapped(req)
                self._retire(req)
                continue
            if len(self.running) >= self.config.max_batch_size:
                break

            handle = req.swap_handle
            assert handle is not None, "a SWAPPED request must hold a swap handle"

            # Its own blocks, plus one step of growth for everything that will
            # then be running (itself included).
            headroom = sum(
                r.blocks.blocks_needed_for(1) for r in self.running if r.blocks is not None
            )
            need = handle.num_blocks + headroom + 1

            # NOT `can_allocate`, which reserves the watermark. The watermark
            # exists to stop ADMISSION of new work while the running set might
            # not be steppable; a swapped request is not new work — it was
            # admitted, ran, and had its memory taken away. Holding it behind the
            # admission watermark starves it: under sustained pressure the
            # watermark is never satisfied, the request parks forever, the
            # scheduler keeps stepping, and the client eventually times out.
            #
            # Measured (job 11608501): the swap arm logged 36 preemptions at a
            # preemption RATE of 0.0000 — an enormous step count with nothing
            # completing — and e2e p99 of 179,954 ms at longer lengths, which is
            # the client timeout rather than a latency.
            #
            # `need` already includes one step of growth for everything that will
            # be running, so this is not unbounded: it is the same headroom
            # `allocate` gives an already-admitted sequence that crosses a block
            # boundary (see `SequenceBlocks.append`).
            if self.allocator.num_free < need and not self._reclaim_cache(need):
                if self.allocator.num_free == self.allocator.num_blocks:
                    # The pool is entirely free and this sequence still does not
                    # fit. No amount of waiting changes that, and silently
                    # parking it forever is the worst available outcome: the
                    # client hangs and the host memory is never reclaimed.
                    self._fail_unschedulable(req, need)
                    continue
                break

            blocks = SequenceBlocks(self.allocator, seq_id=handle.seq_id)
            blocks.append(handle.num_tokens)
            if len(blocks.block_ids) != handle.num_blocks:
                raise RuntimeError(
                    f"resume mismatch for {handle.request_id!r}: {len(blocks.block_ids)} "
                    f"blocks allocated, {handle.num_blocks} swapped out"
                )
            self._pending_ops.append(SwapIn(handle.key, tuple(blocks.block_ids)))
            self.preemption.bytes_swapped_in += handle.nbytes
            self._pending_resumes.append((handle.key, self.step_count - req.preempted_at_step))

            self._release_swap(handle)
            req.swap_handle = None
            req.blocks = blocks
            # Prefill position and output history are untouched by a swap, so
            # the request resumes at the exact token it was interrupted on —
            # including a victim that had not finished its prefill.
            req.state = RequestState.DECODE if req.prefill_done else RequestState.PREFILL

            self._drop_swapped(req)
            self.running.append(req)
            n += 1
        return n

    def _drop_swapped(self, req: Request) -> None:
        if req in self.swapped:
            self.swapped.remove(req)

    def _fail_oversized(self, req: Request, need: int) -> None:
        """
        The last running sequence cannot take one step even with the whole pool.

        This is the one case preemption genuinely cannot fix, and it must not be
        silent: the alternative is a request that is evicted and readmitted
        forever while throughput reads zero and no error is ever raised.
        """
        req.state = RequestState.FAILED
        req.error = (
            f"sequence outgrew the KV pool: needs {need} more block(s) for its next "
            f"step, holds {req.blocks.num_blocks if req.blocks else 0} of "
            f"{self.allocator.num_blocks}, and it is the only running request — "
            "preemption cannot free memory that nobody else is holding."
        )
        self._retire(req)
        self.running.remove(req)

    def _fail_unschedulable(self, req: Request, need: int) -> None:
        """A swapped sequence that cannot fit in an empty pool. Fail it loudly."""
        req.state = RequestState.FAILED
        req.error = (
            f"cannot resume: needs {need} blocks but the pool holds "
            f"{self.allocator.num_blocks} (watermark {self.allocator.watermark_blocks}). "
            "The sequence outgrew the KV pool; admission should have capped its length."
        )
        self._drop_swapped(req)
        self._retire(req)

    # -- retirement ---------------------------------------------------------

    def _retire_finished(self) -> int:
        still_running, n = [], 0
        for req in self.running:
            if req.is_terminal():
                self._retire(req)
                n += 1
            else:
                still_running.append(req)
        self.running = still_running

        # Swapped requests can be cancelled while parked. They hold no GPU
        # blocks but they DO hold host memory, and a queue nobody sweeps is a
        # leak that only shows up as pinned memory the process never returns.
        for req in list(self.swapped):
            if req.is_terminal():
                self._drop_swapped(req)
                self._retire(req)
                n += 1
        return n

    def _cache_insert(self, req: Request) -> None:
        """
        Publish this request's COMPLETED blocks into the prefix cache.

        The only hard part is saying precisely which tokens have KV resident,
        because publishing one token more than is actually computed caches a block whose
        tail slots were never written, and a later reader would attend over
        uninitialised memory with no symptom.

        THE ONLY TOKEN STREAM THAT IS ALWAYS RIGHT IS `prompt_ids + output_ids`.
        Logical position p of this sequence holds the p'th token of that stream,
        for every request, on every path — because that IS the sequence. So the
        published ids are that stream truncated to `blocks.num_tokens`, the block
        table's own account of how many positions it holds. The two cannot
        disagree, and `insert` keeps only whole blocks, dropping the ragged tail.

        WHY NOT `prefill_ids + output_ids[:-1]`, WHICH IS WHAT THIS USED TO SAY
        ----------------------------------------------------------------------
        For a request that was never preempted the two agree exactly, which is
        why the CPU suite and every unpreempted GPU gate passed. They come apart
        the moment RECOMPUTE resumes a request: `prefill_ids` is then
        `prompt + generated-so-far`, and `output_ids` STILL HOLDS THOSE SAME
        GENERATED TOKENS (deliberately — `_preempt_recompute` never rewrites the
        client's output). Concatenating the two republishes `t1..tk` a second
        time, so every block past the resume point is filed in the trie under
        tokens that are not the tokens its KV was computed from. Nothing raises:
        the block is real, its KV is real, and the *key* is a lie. The next
        request whose prompt happens to walk that path is handed KV for a
        different token sequence — R6 exactly, arriving through R3's door.

        The truncation to `num_tokens` also subsumes the old `[:-1]`.
        `output_ids[-1]` was sampled by the step that just ran and does not
        become an input until the next one, so no block table ever counts it.
        """
        cache = self.prefix_cache
        if cache is None or not cache.enabled:
            return
        if req.blocks is None or req.blocks.is_freed or not req.blocks.block_ids:
            return

        n = req.blocks.num_tokens
        if n < cache.block_size:
            return
        ids = (list(req.prompt_ids) + list(req.output_ids))[:n]
        if len(ids) < cache.block_size:
            return
        cache.insert(ids, req.blocks.block_ids)

    def _retire(self, req: Request) -> None:
        """
        Release a request's memory. MUST be idempotent and MUST run on every
        exit path — normal finish, EOS, cancellation, error.

        A leak here is invisible for one request and fatal over a benchmark:
        capacity silently falls until admission starts failing for no apparent
        reason. Cancellation is the dangerous path, because it is the one that
        does not go through the normal completion code.
        """
        # PUBLISH BEFORE FREEING, and the order is the entire point. `insert`
        # takes the cache's own reference on each block it keeps, so a block
        # that goes on to be cached never reaches refcount 0 and is never
        # returned to the free list. Freeing first and inserting after would
        # hand the trie block ids the allocator has already given away — R7 with
        # extra steps.
        #
        # This is also where multi-turn conversational reuse comes from: the
        # tokens published here are prompt PLUS generated, so turn n+1, whose
        # prompt contains turn n's full history, walks straight down the trie.
        self._cache_insert(req)
        if req.images is not None:
            self.encode_stage.on_retire(req)
        if not req.finished_at:
            req.finished_at = time.perf_counter()
        if req.session_id is not None:
            if req.session_returns and req.state == RequestState.FINISHED:
                self._session_service[req.session_id] = (
                    self._session_service.get(req.session_id, 0)
                    + req.prompt_len + len(req.output_ids))
            else:
                # Last turn (or failed): forget the session so these maps stay
                # bounded by the number of LIVE sessions.
                self._session_service.pop(req.session_id, None)
                self._session_first.pop(req.session_id, None)
        kept_by_retention = self.retention is not None and self.retention.on_retire(req)
        if kept_by_retention:
            pass    # PIN: the session's blocks stay referenced through the tool wait
        elif (req.export_kv_s is not None and req.state == RequestState.FINISHED
                and req.blocks is not None and not req.blocks.is_freed):
            # P/D prefill: keep the blocks; a decode server will pull them.
            # The prompt's KV is exactly blocks.num_tokens positions (the one
            # generated token's KV was never computed).
            lid = req.lease_id or f"lease-{req.request_id}"
            req.lease_id = lid
            self.leases[lid] = KVLease(lid, req.request_id, req.blocks, req.blocks.num_tokens,
                                       self.clock() + req.export_kv_s)
            self.lease_stats["granted"] += 1
        elif req.blocks is not None and not req.blocks.is_freed:
            req.blocks.free()
        # Host swap space is memory too, and it is the kind nobody notices
        # leaking: no allocator invariant covers it and it shows up only as a
        # process whose RSS never comes back down.
        if req.swap_handle is not None:
            self._release_swap(req.swap_handle)
            req.swap_handle = None
        if req.on_finish:
            req.on_finish(req)
        self.finished.append(req)

    # -- P/D: leases (prefill side) ------------------------------------------

    def release_lease(self, lease_id: str) -> bool:
        """Decode server pulled the KV (or gave up). Idempotent."""
        lease = self.leases.pop(lease_id, None)
        if lease is None:
            return False
        if not lease.blocks.is_freed:
            lease.blocks.free()
        self.lease_stats["released"] += 1
        return True

    def _expire_leases(self) -> int:
        if not self.leases:
            return 0
        now = self.clock()
        dead = [lid for lid, lease in self.leases.items() if lease.expires_at <= now]
        for lid in dead:
            lease = self.leases.pop(lid)
            if not lease.blocks.is_freed:
                lease.blocks.free()
        self.lease_stats["expired"] += len(dead)
        return len(dead)

    # -- P/D: injection (decode side) ----------------------------------------

    def add_prefilled(self, req: Request, first_token: int) -> bool:
        """
        Queue a request whose prompt KV was computed elsewhere. `req.kv_source`
        is the connector payload; `first_token` is what the prefill server
        already emitted. Returns False when the queue is full (load shedding,
        same rule as `add_request`).
        """
        if len(self.waiting) + len(self.injecting) >= self.config.max_waiting:
            return False
        nbytes = _host_payload_bytes(req.kv_source)
        if nbytes and (self.injecting_host_bytes + nbytes
                       > self.config.max_injecting_host_bytes):
            return False
        req.output_ids = [int(first_token)]
        req.arrival_seq = next(self._arrivals)
        self.injecting.append(req)
        return True

    @property
    def injecting_host_bytes(self) -> int:
        return sum(_host_payload_bytes(r.kv_source) for r in self.injecting)

    def _admit_prefilled(self) -> int:
        """
        Give each queued prefilled request blocks for its prompt, and plan the
        InjectKV that fills them before this step's forward pass. The request
        joins `running` already in DECODE: its next step feeds the first token.
        """
        self.injected_this_step = []
        n = 0
        still = []
        for req in self.injecting:
            if req.is_terminal():
                self._retire(req)
                continue
            if len(self.running) >= self.config.max_batch_size:
                still.append(req)
                continue
            need_tokens = len(req.prompt_ids)
            blocks = SequenceBlocks(self.allocator, seq_id=req.arrival_seq)
            need = blocks.blocks_needed_for(need_tokens + 1)
            # Reclaim idle cached blocks first, exactly as `_can_admit` does for
            # a local prompt. Without it a decode replica whose pool has filled
            # with cached blocks of FINISHED requests never admits another
            # transfer (job 17129719: 14059 of 14087 blocks cached, 0 reclaimed,
            # 1141 prefill leases expired while the decode side spun idle).
            if not self.allocator.can_allocate(need) and not self._reclaim_cache(need):
                still.append(req)
                continue
            blocks.append(need_tokens)
            req.blocks = blocks
            req.prefill_pos = need_tokens
            req.state = RequestState.DECODE
            self._pending_ops.append(InjectKV(req.request_id, req.kv_source,
                                              tuple(blocks.block_ids)))
            req.kv_source = None            # the op owns the payload now
            self.running.append(req)
            self.injected_this_step.append(req)
            n += 1
        self.injecting = still
        return n

    def cancel(self, request_id: str) -> bool:
        """
        Client disconnected. Mark for retirement at the next step boundary.

        Not freed inline: this may be called from the HTTP layer while a step is
        mid-flight, and freeing blocks out from under a running forward pass
        would corrupt the batch. Marking is safe; the scheduler collects it.
        """
        for req in self.running:
            if req.request_id == request_id and not req.is_terminal():
                req.state = RequestState.CANCELLED
                return True
        for req in self.waiting:
            if req.request_id == request_id and not req.is_terminal():
                req.state = RequestState.CANCELLED
                return True
        # Swapped requests are still live requests with a client attached. A
        # cancel that silently missed them would leave host memory pinned until
        # the sequence resumed and finished generating output nobody wants.
        for req in self.swapped:
            if req.request_id == request_id and not req.is_terminal():
                req.state = RequestState.CANCELLED
                return True
        for req in self.injecting:
            if req.request_id == request_id and not req.is_terminal():
                req.state = RequestState.CANCELLED
                return True
        for req in self.encoding:
            if req.request_id == request_id and not req.is_terminal():
                req.state = RequestState.CANCELLED
                return True
        return False

    # -- introspection ------------------------------------------------------

    @property
    def has_work(self) -> bool:
        if self.running or self.waiting or self.swapped or self.injecting:
            return True
        # Requests in ENCODING count only while a step could do something for
        # them. While they wait on CPU preprocessing there is nothing to step.
        return bool(self.encoding) and self.encode_stage.actionable()

    def snapshot(self) -> dict[str, Any]:
        snap = {
            "step": self.step_count,
            "running": len(self.running),
            "waiting": len(self.waiting),
            "swapped": len(self.swapped),
            "finished": len(self.finished),
            "blocks_free": self.allocator.num_free,
            "blocks_used": self.allocator.num_used,
            "block_utilization": round(self.allocator.utilization, 4),
            "preemption_policy": str(self.config.preemption_policy),
            "slow_step_count": self.slow_step_count,
            "slow_steps": list(self.slow_steps),
        }
        if self.leases or any(self.lease_stats.values()):
            snap["kv_leases_held"] = len(self.leases)
            snap["kv_lease_blocks_held"] = sum(len(lz.blocks.block_ids)
                                               for lz in self.leases.values())
            snap.update({f"kv_leases_{k}": v for k, v in self.lease_stats.items()})
        if self.injecting:
            snap["injecting"] = len(self.injecting)
        if self.retention is not None:
            snap.update({f"retention_{k}": v for k, v in self.retention.snapshot().items()})
        snap.update(self.preemption.as_dict())
        if self.prefix_cache is not None:
            # Prefixed rather than merged flat: `evictions` means something
            # different here than it would for preemption, and R16 is the
            # standing lesson about two quantities sharing one metric name.
            snap.update(
                {f"cache_{k}": v for k, v in self.prefix_cache.snapshot().items()
                 if k != "definitions"}
            )
        if self.encode_stage.seen:
            snap.update({f"mm_{k}": v for k, v in self.encode_stage.snapshot().items()})
            snap.update({f"image_cache_{k}": v
                         for k, v in self.image_cache.stats().as_dict().items()})
        if self._swap is not None:
            snap["swap_bytes_in_use"] = self._swap.bytes_in_use
            snap["swap_bytes_peak"] = self._swap.peak_bytes
        return snap

    def run_until_idle(self, max_steps: int = 100_000) -> int:
        """Drive to completion. Testing and offline batch use; the server awaits steps."""
        steps = 0
        while self.has_work and steps < max_steps:
            self.step()
            steps += 1
        return steps


def _host_payload_bytes(src: Any) -> int:
    """Bytes of host memory a queued P/D payload holds (0 for a device pull)."""
    k = getattr(src, "k", None)
    v = getattr(src, "v", None)
    if k is None or v is None or not hasattr(k, "numel"):
        return 0
    return int(k.numel() * k.element_size() + v.numel() * v.element_size())
