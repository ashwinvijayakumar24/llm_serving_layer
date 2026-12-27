"""
The replica's HTTP surface: OpenAI-compatible ingress, SSE streaming, cancellation.

WHAT THIS FILE EXISTS TO FIX
----------------------------
`vendor/llm_inference_engine/engine/server.py:69` iterates a BLOCKING SYNCHRONOUS
generator inside an `async def` event stream:

    async def _event_stream():
        for token_id in generate(_model, token_ids, sampler_fn, ...):
            yield f"data: ...\\n\\n"

`generate()` is an ordinary generator whose `next()` runs a full forward pass on
the GPU. There is no `await` anywhere between tokens, so from the moment the
first request enters that loop until it emits EOS, the event loop cannot run any
other callback: not the ASGI server's read of a second request, not another
stream's writer, not a disconnect notification. Request 2's TTFT therefore
CONTAINS request 1's entire decode. The server is concurrent in syntax and
serial in behaviour, and any p99-under-load number measured against it is a
statement about arrival order, not about the system.

That is not a performance bug that batching happens to also fix. It is the
reason a "concurrency" claim about that server cannot be made at all, and
undoing it is the entire point of this module.

THE CONCURRENCY MODEL (docs/ARCHITECTURE.md §7 — implemented here, not restated)
-------------------------------------------------------------------------------
ONE asyncio event loop carries HTTP ingress, SSE writing, and disconnect
detection. The scheduler runs on that same loop as a COOPERATIVE TASK
(`SchedulerLoop`), and every iteration of that task is one bounded forward pass
followed by an `await`.

**Why a bounded step is the whole mechanism.** A cooperative task only leaves
the loop responsive if it gives the loop back promptly. `Scheduler.step()` is
synchronous and un-interruptible once entered, so the loop's worst-case latency
to any other callback is exactly one step's duration. What bounds a step is
`SchedulerConfig.max_prefill_tokens`: decodes contribute one token each and
prefills are capped at that many prompt tokens per step across the whole batch
(`serving/scheduler/scheduler.py:_select_batch`). Raise that cap and every
concurrent request's ITL tail rises with it; there is no separate knob for
"responsiveness". The throughput feature and the concurrency model are the same
mechanism, which is why this file must not be read without reading that one.

**One CUDA stream, one thread.** The model is touched only from
`SchedulerLoop.run`'s call to `Scheduler.step()`, on the loop thread. The engine
has zero thread safety — no locks anywhere in `engine/server.py` or
`engine/scheduler.py` — so a thread
pool here would be a correctness bug wearing a performance costume. Batching IS
the parallelism; there is no intra-replica parallelism across requests.

**The handoff.** Each in-flight request owns an `asyncio.Queue`. The scheduler
writes to it through `Request.on_token` / `Request.on_finish`, which run inside
`step()` on this same loop, so `put_nowait` on an unbounded queue is both
non-blocking and safe. The SSE writer awaits that queue. No lock, no thread, no
`run_coroutine_threadsafe` — those become necessary only if the escape hatch in
ADR-007 is ever taken.

CANCELLATION IS A MEMORY PROBLEM, NOT A TIDINESS PROBLEM
--------------------------------------------------------
A disconnected client whose request keeps running holds its KV blocks until
`max_tokens`. The pool is finite and SHARED, so a disconnect-heavy workload
drains it and admission starts failing for requests that have nothing to do with
the disconnects — with no error, no exception, and no metric that obviously
points at the cause. Every exit path from the SSE generator therefore reaches
`scheduler.cancel(request_id)`, and both mechanisms are handled because which
one fires depends on the ASGI server:

  * `await request.is_disconnected()` polled between chunks — Starlette's read of
    an `http.disconnect` message.
  * `GeneratorExit` / `asyncio.CancelledError` raised at the `yield` when the
    server tears the response down — Starlette's `StreamingResponse` runs a
    disconnect listener that cancels the streaming task, so under uvicorn this
    is usually the one that actually fires.

Both funnel into one `finally:`. `Scheduler.cancel` only MARKS the request; the
blocks are freed at the next step boundary, because freeing them inline from the
HTTP layer could pull memory out from under a forward pass that is mid-flight.

TIMING (docs/RISK_REGISTER.md R2)
---------------------------------
`/metrics` reports `step_duration_host_ms`, measured with `time.perf_counter()`
around `Scheduler.step()`. That is honest ONLY because the step currently
contains a device->host copy: `torch.argmax(logits, dim=-1).tolist()` in
`Scheduler.step` forces a CUDA synchronisation, so the host clock sees execution
rather than kernel-launch queueing. If sampling ever moves on-device — which is
exactly what `forward_varlen` returning a device tensor invites — this number
silently becomes a measure of launch queueing, gets FASTER, and stays plausible.
It is named for its clock, excluded from the registered metric namespace, and
labelled in the payload as diagnostic-only for that reason. Client-side timings
(bench/loadgen.py) are unaffected: they measure network-observable behaviour,
which is what they should measure.

METRIC NAMES (docs/RISK_REGISTER.md R16)
----------------------------------------
Names that already exist in `serving/metrics/artifact.py`'s REGISTRY are reused
for exactly the quantity the REGISTRY says they mean, and their specs are echoed
into the payload. Everything else is server-local and deliberately named so it
cannot be mistaken for one of them. `queue_wait_ms` is registered but is NOT
emitted here: it is defined as *intended dispatch -> admission*, and the server
cannot observe intended dispatch — only the load generator knows it. Emitting
arrival-to-admission under that name would be the engine's `peak_mem_mb`
mistake with a different label.

`GET /metrics/prometheus` exposes the same state in the Prometheus text format
(`serving/metrics/prometheus.py`), under the same name policy. It is additive:
the JSON `/metrics` above is what the benchmark harness reads and is unchanged.

A CUDA ERROR IS FATAL TO THIS REPLICA (docs/RISK_REGISTER.md R10)
-----------------------------------------------------------------
`SchedulerLoop.run` checks for CUDA errors once per step
(`serving/metrics/cuda_guard.py`, frequency set by
`ServerConfig.cuda_check_every_n_steps`). An unchecked launch failure does not
raise: the forward pass returns a correctly-shaped tensor of garbage, argmax
picks a token, and the replica emits plausible text at full throughput with every
metric green. That is why the check exists and why finding one is terminal — the
context is poisoned and cannot be reset in-process under PyTorch's caching
allocator.

The error therefore lands in the same handler as any other failed step: the loop
marks itself unhealthy, fails EVERY in-flight stream explicitly with an error
chunk (so the fault appears in the client's accounting rather than as a timeout),
stops stepping, and `/health` returns 503 with `fatal.kind == "cuda"` so a router
quarantines the replica instead of retrying into it. The per-step
`torch.cuda.synchronize()` is also what keeps `step_duration_host_ms` a measure
of execution rather than launch queueing (R2), so it is not purely a cost.
"""

from __future__ import annotations

import asyncio
import contextlib
import faulthandler
import itertools
import json
import math
import os
import signal
import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from serving.metrics import prometheus as prom
from serving.metrics.artifact import REGISTRY
from serving.metrics.cuda_guard import CudaFatalError, CudaGuard
from serving.sampling import SamplingParams
from serving.scheduler.scheduler import EOS_IDS
from serving.scheduler.scheduler import Request as SchedRequest

# Seconds a single engine step may run before every thread's stack is dumped
# to stderr (0 = off). Diagnostic for wedged steps; see EngineLoop.run.
_STEP_WATCHDOG_S = float(os.environ.get("SERVING_STEP_WATCHDOG_S", "0"))

# `kill -USR1 <pid>` prints every thread's stack to stderr without stopping the
# server. Benchmark scripts send it when a server misses its health deadline
# (job 17099905: a replica printed its config and then went silent for 600 s).
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True)

__all__ = [
    "ChatMessage",
    "ChatCompletionRequest",
    "ChatTokenizer",
    "HFChatTokenizer",
    "SchedulerLoop",
    "ServerMetrics",
    "ServerConfig",
    "create_app",
    "build_default_app",
]

MODEL_ID_DEFAULT = "llama-3.2-1b-instruct"

# Metric names taken from serving/metrics/artifact.py's REGISTRY. Listed
# explicitly so that adding one to the payload without registering it — or
# reusing a registered name for a different quantity — fails at import time
# rather than in a comparison six weeks later (R16).
REGISTERED_SERVER_METRICS = ("output_tok_s", "host_rss_mb", "gpu_mem_mb")
for _name in REGISTERED_SERVER_METRICS:
    REGISTRY.get(_name)


# ---------------------------------------------------------------------------
# Wire schema
# ---------------------------------------------------------------------------


class ImageURL(BaseModel):
    url: str


class ContentPart(BaseModel):
    """One OpenAI-style content part: `{"type": "text", "text": ...}` or
    `{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`."""

    type: str
    text: str | None = None
    image_url: ImageURL | str | None = None


class ChatMessage(BaseModel):
    role: str
    content: str | list[ContentPart]
    """A string, or a list of text and image parts in the order they should
    appear in the prompt. Images are accepted as base64 data URLs only."""


class PDDecodeRequest(BaseModel):
    """Decode half of a disaggregated request: the prompt, the token prefill emitted, the KV."""

    prompt_ids: list[int] = Field(min_length=1)
    first_token: int
    kv: dict
    max_tokens: int = Field(default=128, ge=2)
    ignore_eos: bool = False
    stream: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=100.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int | None = None


class ChatCompletionRequest(BaseModel):
    """
    The subset of the OpenAI chat-completions body this replica honours.

    `temperature` / `top_p` / `top_k` / `seed` are honoured on device
    (serving/sampling.py, Phase 0.6). temperature=0 — the default — is exactly
    the argmax every correctness gate in this project is stated over, so those
    gates are unchanged. A `seed` makes a sampled request reproducible
    regardless of what it is batched with.
    """

    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    max_tokens: int = Field(default=128, ge=1)
    ignore_eos: bool = Field(
        default=False,
        description=(
            "Generate exactly max_tokens, ignoring EOS. A BENCHMARK control, not a "
            "serving feature: methodology §4 requires output length to be controlled "
            "rather than model-determined, or a scheduling change silently changes "
            "how much work each request represents."
        ),
    )
    stream: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=100.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    seed: int | None = None
    # Phase 3, agent sessions. Not part of the OpenAI schema: a client that
    # does not send them gets ordinary request handling.
    session_id: str | None = Field(default=None, max_length=256)
    session_returns: bool = Field(
        default=False,
        description="This call ends on a tool call and the session will send another "
                    "turn; the server may retain its KV through the tool wait.")
    expected_wait_s: float | None = Field(default=None, ge=0.0, le=3600.0)
    tool: str | None = Field(default=None, max_length=128)
    stream_options: dict[str, Any] | None = None
    """OpenAI's `{"include_usage": true}`: a streaming response then ends with
    one extra chunk carrying `usage` (and `timings`, and `mm` for an image
    request) before `[DONE]`."""
    # Images. `longest_edge` is this server's own spelling; `mm_processor_kwargs`
    # is the form vLLM's chat API takes, so one client body works on both.
    longest_edge: int | None = None
    mm_processor_kwargs: dict[str, Any] | None = None
    return_token_ids: bool = False
    """Non-streaming only: add `token_ids` (every generated id, a stop token
    included) to the choice. The correctness gates compare ids, because two
    different id sequences can decode to the same text."""


class PDPrefillRequest(ChatCompletionRequest):
    """Prefill half: a normal chat request plus how long to hold its KV, and how it will leave."""

    kv_lease_s: float = Field(default=30.0, gt=0.0, le=600.0)
    kv_transport: str = Field(default="cuda_ipc", pattern="^(cuda_ipc|host)$")


# ---------------------------------------------------------------------------
# Tokenizer seam
# ---------------------------------------------------------------------------


@runtime_checkable
class ChatTokenizer(Protocol):
    """
    The only thing this module needs from a tokenizer.

    Narrow on purpose: it is what makes the whole HTTP surface constructible
    with no GPU, no weights, and no `transformers` import, which is why the
    concurrency test below can be a CI test instead of a manual one.
    """

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        """Chat template applied, generation prompt appended. Prompt token ids."""

    def decode(self, token_ids: Sequence[int]) -> str:
        """Detokenize. Special tokens are expected to render as ''."""


class HFChatTokenizer:
    """Adapter over a HuggingFace `AutoTokenizer`, matching engine/server.py:55,70."""

    def __init__(self, tokenizer: Any, profile: Any = None):
        self._tok = tokenizer
        # A multimodal profile (SmolVLM2) means the prompt is built here, from
        # the layout in serving/multimodal/prompt.py, and not by the tokenizer's
        # own chat template: that template iterates `message["content"]` as a
        # list of parts, so a plain string content would be walked character by
        # character. Building it here also guarantees that a text-only prompt
        # and an image prompt share one definition of the layout.
        self._multimodal = bool(getattr(profile, "is_multimodal", False))

    def encode_text(self, text: str) -> list[int]:
        """Plain tokenization: no chat template and no special token added."""
        out = self._tok.encode(text, add_special_tokens=False)
        ids = getattr(out, "ids", out)
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return [int(i) for i in ids]

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        """
        Chat messages -> token ids, with the return type CHECKED rather than assumed.

        `apply_chat_template` does not have a stable return type across
        transformers versions: depending on version and defaults it returns
        `list[int]`, a nested `list[list[int]]` for a batch, a `BatchEncoding`,
        or — on transformers 5.x — a plain STRING.

        The string case is why this method is not a one-liner. `list("<|begin_of…")`
        is a list of single CHARACTERS, which is a perfectly valid Python list
        that flows all the way down to `torch.tensor(...)` before dying with
        `ValueError: too many dimensions 'str'` from inside the scheduler step —
        an error naming neither the tokenizer nor the chat template. It cost a
        GPU job to localise (job 11599044: every request returned a well-formed,
        empty SSE stream and HTTP 200).

        `engine/server.py:55` does `list(apply_chat_template(...))` too, so the
        engine's reference server has the same latent bug on this transformers
        version. Not fixed there: that path is out of scope here, but it is worth
        knowing before trusting it.
        """
        if self._multimodal:
            from serving.multimodal import prompt as mm_prompt

            ids = mm_prompt.build_chat_ids(
                [(m["role"], [m["content"]]) for m in messages], (), self.encode_text)
            if not ids:
                raise TypeError("encode_chat produced no tokens")
            return ids

        out = self._tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )

        # BatchEncoding / dict
        if hasattr(out, "get") and not isinstance(out, list | str):
            out = out.get("input_ids", out)
        # Tensors
        if hasattr(out, "tolist"):
            out = out.tolist()
        # Batched: [[ids]] -> [ids]
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]

        if isinstance(out, str):
            raise TypeError(
                "apply_chat_template returned a string despite tokenize=True "
                f"(transformers version issue). Got: {out[:80]!r}. "
                "Tokenize explicitly instead of iterating the string — "
                "list(str) yields characters and fails much later, inside the "
                "scheduler, as 'too many dimensions str'."
            )
        ids = list(out)
        if not ids or not all(isinstance(i, int) for i in ids):
            bad = next((type(i).__name__ for i in ids if not isinstance(i, int)), "empty")
            raise TypeError(
                f"encode_chat must produce a non-empty list[int]; got {len(ids)} "
                f"items containing {bad}. Anything else reaches torch.tensor() and "
                "dies with an error that names neither the tokenizer nor this call."
            )
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Per-request handoff
# ---------------------------------------------------------------------------


@dataclass
class _Stream:
    """
    The scheduler -> SSE-writer channel for one request.

    UNBOUNDED, deliberately. A bounded queue would mean the scheduler blocks (or
    drops tokens) when one client reads slowly, and a scheduler that blocks on a
    slow socket has turned one slow client into a head-of-line stall for every
    other request in the batch. The bound that actually matters is `max_tokens`,
    and the guard against a client that never reads is the disconnect path.

    `on_token` / `on_finish` are called from inside `Scheduler.step()`, on this
    same event loop and this same thread, so `put_nowait` is correct and no
    thread-safe handoff is needed.
    """

    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    finished: bool = False

    def on_token(self, token_id: int) -> None:
        self.queue.put_nowait(("token", token_id))

    def on_finish(self, req: SchedRequest) -> None:
        self.finished = True
        self.queue.put_nowait(("finish", req))

    def fail(self, message: str) -> None:
        self.finished = True
        self.queue.put_nowait(("error", message))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class ServerMetrics:
    """Counters the harness reads. Cheap, monotonic, and never reset."""

    started_at: float = field(default_factory=time.perf_counter)
    requests_received: int = 0
    requests_shed_429: int = 0
    requests_streaming: int = 0
    requests_completed: int = 0
    requests_cancelled: int = 0
    requests_failed: int = 0
    output_tokens_total: int = 0
    prompt_tokens_total: int = 0
    empty_detokenizations_total: int = 0
    """
    Tokens whose detokenization was the empty string — special tokens under
    `skip_special_tokens=True`. Counted rather than emitted as a visible chunk
    (see `_sse_stream`), so suppressing them cannot hide a template that emits
    dozens of them.
    """

    histograms: dict[str, prom.Histogram] = field(default_factory=lambda: {
        "ttft_from_arrival_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "itl_server_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "e2e_from_arrival_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "step_duration_host_ms": prom.Histogram(prom.STEP_BUCKETS_MS),
        # Per-stage server timers, observed once per completed request. The
        # first three are observed for image requests only.
        "mm_preprocess_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "mm_encode_wait_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "mm_encode_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "prefill_server_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
        "decode_server_ms": prom.Histogram(prom.LATENCY_BUCKETS_MS),
    })
    """
    Fixed-bucket histograms for the Prometheus endpoint. Bounded memory and no
    sample retention, because `observe` runs once per token on the request path.

    NAMED FOR WHAT THE SERVER CAN ACTUALLY SEE (R16). These are `*_from_arrival`
    / `*_server`, not `ttft_ms` / `itl_ms` / `e2e_ms`: the registered metrics are
    defined from the client's INTENDED DISPATCH, and the interval between
    intended dispatch and arrival here is exactly the coordinated-omission
    interval (R1) that this process cannot observe. Published latency numbers
    come from bench/loadgen.py; these are for dashboards and alerts.
    """

    def observe(self, name: str, value_ms: float) -> None:
        hist = self.histograms.get(name)
        if hist is not None:
            hist.observe(value_ms)

    @property
    def uptime_s(self) -> float:
        return max(1e-9, time.perf_counter() - self.started_at)


# ---------------------------------------------------------------------------
# The cooperative scheduler task
# ---------------------------------------------------------------------------


class SchedulerLoop:
    """
    Drives `Scheduler.step()` forever, on the HTTP event loop, yielding between
    iterations.

    Two awaits, and they answer two different questions:

      * IDLE — `await asyncio.sleep(idle_sleep_s)`. With no work there is nothing
        to step, and a bare `sleep(0)` here would spin a core at 100% doing
        nothing, which on a shared node is a benchmark hazard for every other
        job. A few milliseconds of added admission latency on the first request
        of an idle period is a fair price and is bounded by `idle_sleep_s`.

      * BUSY — `await asyncio.sleep(0)`. Yields to the loop exactly once per
        step, so every ready callback (a new POST, an SSE write, a disconnect)
        runs between forward passes, and then comes straight back. Sleeping a
        nonzero amount here would insert idle GPU time into every step and cap
        throughput for no reason; not yielding at all would reproduce the engine's
        bug with extra steps.

    So the loop's responsiveness is: one step's duration, and nothing else. That
    is the claim `SchedulerConfig.max_prefill_tokens` has to keep true.
    """

    def __init__(
        self,
        scheduler: Any,
        metrics: ServerMetrics,
        idle_sleep_s: float = 0.002,
        cuda_guard: CudaGuard | None = None,
    ):
        self.scheduler = scheduler
        self.metrics = metrics
        self.idle_sleep_s = idle_sleep_s
        # Default to a guard rather than to None: "no CUDA error checking
        # anywhere" is the inherited defect (R10), so the safe default has to be
        # ON. On a machine without CUDA every entry point is a no-op, which is
        # why the CPU test suite runs the identical code path.
        self.cuda_guard = cuda_guard if cuda_guard is not None else CudaGuard()

        self.steps = 0
        self.idle_polls = 0
        self.step_time_total_s = 0.0
        self.step_time_max_s = 0.0
        self.last_error: str | None = None
        self.fatal_kind: str | None = None
        self.healthy = True

        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._streams: dict[str, _Stream] = {}

    # -- lifecycle ----------------------------------------------------------

    def ensure_started(self) -> None:
        """
        Start the task if it is not already running on THIS loop.

        Idempotent, and called from the request path as well as from the ASGI
        lifespan. That is not belt-and-braces: `httpx.ASGITransport` does not run
        the lifespan protocol at all, so an app tested through it would otherwise
        have no scheduler and every request would hang. Making startup lazy is
        what keeps the production wiring and the test wiring the same object.
        """
        running = asyncio.get_running_loop()
        if self._task is not None and not self._task.done() and self._loop is running:
            return
        if self.fatal_kind is not None:
            # A loop that stopped on a fatal error stays stopped. Restarting it
            # from the request path is how the eager tp=2 freeze happened (job
            # 17127052): rank 0 raised after broadcasting plan 2639, the next
            # request started a fresh loop, and its broadcast of plan 2640 met
            # a worker still waiting in plan 2639's all-reduce. Under TP the
            # ranks are out of step after a failed step; only a restart fixes it.
            return
        self._loop = running
        self._task = running.create_task(self.run(), name="scheduler-loop")

    async def aclose(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def _record_fatal(self, kind: str, message: str) -> None:
        """Keep the FIRST fatal error and print its traceback. A later error
        is usually a consequence of the first (job 17127052: the gloo
        'connection closed' that replaced the real error 600 s later)."""
        import sys
        import traceback

        print(f"[engine] fatal {kind} error at step {self.steps}: {message}",
              file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        if self.fatal_kind is None:
            self.last_error = message
            self.fatal_kind = kind
        self.healthy = False

    # -- stream registry ----------------------------------------------------

    def register(self, request_id: str, stream: _Stream) -> None:
        self._streams[request_id] = stream

    def unregister(self, request_id: str) -> None:
        self._streams.pop(request_id, None)

    # -- the loop -----------------------------------------------------------

    async def run(self) -> None:
        while True:
            if not self.scheduler.has_work:
                self.idle_polls += 1
                await asyncio.sleep(self.idle_sleep_s)
                continue

            t0 = time.perf_counter()
            if _STEP_WATCHDOG_S > 0:
                # Dump every thread's stack if this step runs too long. A wedged
                # TP rank 0 (job 17106105) blocks this loop without raising, so
                # nothing else would say WHERE it is stuck.
                faulthandler.dump_traceback_later(_STEP_WATCHDOG_S, repeat=True)
            try:
                self.scheduler.step()
                # THE DECLARED CUDA CHECK POINT (R10). Inside the try, so a
                # poisoned context takes exactly the same terminal path as a
                # thrown step — the difference is only what `fatal_kind` says.
                # Placed AFTER step() and inside the timed region because the
                # synchronise is also what makes the host clock below measure
                # execution rather than kernel-launch queueing (R2).
                self.cuda_guard.maybe_check("scheduler.step", self.steps)
            except asyncio.CancelledError:
                raise
            except CudaFatalError as exc:
                # A CUDA error is FATAL TO THE REPLICA and is never retried. The
                # context is poisoned; every subsequent forward pass returns
                # garbage of the correct shape, which the client cannot tell from
                # a correct answer. Continuing would convert a detected fault
                # back into the silent-wrong-output mode the check exists to
                # prevent, so this replica stops serving and says so.
                self._record_fatal("cuda", str(exc))
                self.healthy = False
                for stream in list(self._streams.values()):
                    stream.fail(self.last_error)
                self._streams.clear()
                return
            except Exception as exc:  # noqa: BLE001 — see below
                # A failed step is not recoverable by retrying: the batch that
                # failed is still the batch that will be assembled next step, so
                # a retry loop would spin on the same exception while every
                # client waits forever. Fail LOUDLY instead — every in-flight
                # stream is terminated with an error and /health starts returning
                # 503, so an orchestrator sees a dead replica rather than a
                # silently wedged one (docs/ARCHITECTURE.md §8.2).
                self._record_fatal("step", f"{type(exc).__name__}: {exc}")
                self.healthy = False
                for stream in list(self._streams.values()):
                    stream.fail(self.last_error)
                self._streams.clear()
                return
            finally:
                if _STEP_WATCHDOG_S > 0:
                    faulthandler.cancel_dump_traceback_later()
            dt = time.perf_counter() - t0

            self.steps += 1
            self.step_time_total_s += dt
            self.step_time_max_s = max(self.step_time_max_s, dt)
            self.metrics.observe("step_duration_host_ms", dt * 1e3)

            # The single most important line in this file. See the class
            # docstring: one yield per bounded step is what makes the server
            # concurrent instead of merely asynchronous.
            await asyncio.sleep(0)

    def stats(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "healthy": self.healthy,
            "steps_total": self.steps,
            "idle_polls_total": self.idle_polls,
            "idle_sleep_s": self.idle_sleep_s,
            "last_error": self.last_error,
            "fatal_kind": self.fatal_kind,
            "cuda": self.cuda_guard.stats(),
            "step_duration_host_ms": {
                "mean": (self.step_time_total_s / self.steps * 1e3) if self.steps else None,
                "max": self.step_time_max_s * 1e3 if self.steps else None,
                "clock": "time.perf_counter() around Scheduler.step()",
                "sync_note": (
                    "HOST CLOCK, DIAGNOSTIC ONLY (R2). Valid only because "
                    "Scheduler.step() ends in torch.argmax(...).tolist(), a "
                    "device->host copy that forces a CUDA sync. If sampling moves "
                    "on-device this measures kernel-launch queueing, gets faster, "
                    "and stays plausible. Not a registered metric; must not back a "
                    "published number without a CUDA-event measurement."
                ),
            },
        }


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class ServerConfig:
    model_id: str = MODEL_ID_DEFAULT
    idle_sleep_s: float = 0.002
    disconnect_poll_s: float = 0.05
    """
    How often the SSE writer checks `request.is_disconnected()` while waiting for
    the next token. It is a POLL because ASGI exposes disconnect as a message on
    the receive channel, not as a callback. The cost of a longer interval is
    bounded and specific: up to this many extra seconds of a departed client's
    blocks being held. It is not a correctness bound — the `GeneratorExit` path
    covers a server that tears the response down promptly.
    """
    max_tokens_cap: int = 4096
    max_prompt_tokens: int = 8192
    cuda_check_every_n_steps: int = 1
    """
    How often `SchedulerLoop` checks for CUDA errors (R10). 1 = every step,
    n = every n-th step, 0 = never.

    1 by default. The cost is one `torch.cuda.synchronize()` per step, bounded by
    the step's own device time — work the host has to wait for anyway before the
    next step's sampled tokens are usable. What a larger value buys is host time;
    what it costs is that up to n-1 steps of possibly-garbage output are streamed
    to clients before the fault is noticed, and that
    `step_duration_host_ms` loses its synchronisation guarantee on the unchecked
    steps (R2). Both are declared costs, which is the point of the knob.
    """


# ---------------------------------------------------------------------------
# Chunk construction
# ---------------------------------------------------------------------------


def _chunk(completion_id: str, created: int, model_id: str,
           delta: dict[str, Any], finish_reason: str | None) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def _finish_reason(req: SchedRequest) -> str:
    """
    OpenAI's vocabulary, mapped from scheduler state.

    `length` vs `stop` is checked in that order because a request that hits
    `max_tokens` on the same step as EOS is length-limited from the client's
    point of view — it did not get to finish.
    """
    if req.state == "cancelled":
        return "cancelled"
    if req.state == "failed":
        return "error"
    if len(req.output_ids) >= req.max_tokens:
        return "length"
    if req.output_ids and req.output_ids[-1] in EOS_IDS:
        return "stop"
    return "stop"


async def _is_disconnected(request: Request) -> bool:
    """
    Best-effort ASGI disconnect check.

    Wrapped because `Request.is_disconnected()` reads the receive channel, and
    Starlette's own `StreamingResponse` disconnect listener reads the SAME
    channel — under some servers one of the two consumes the message and the
    other raises or blocks. A failure to detect here is not fatal: the
    `GeneratorExit` path in `_sse_stream`'s `finally` still frees the blocks.
    Treating an exception as "not disconnected" keeps a healthy client streaming.
    """
    try:
        return await request.is_disconnected()
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Per-request reporting: usage, stage timers, image statistics
# ---------------------------------------------------------------------------


def _ms(start: float, end: float) -> float | None:
    """Milliseconds between two `perf_counter` stamps; None if either is unset.
    A stage that did not happen is reported as null, never as zero."""
    if not start or not end:
        return None
    return round(max(0.0, end - start) * 1e3, 3)


def _stage_timings(req: SchedRequest) -> dict[str, float | None]:
    """
    Where one request's time went on the server, in milliseconds.

      queue_ms    ready for the language model -> first admitted to a batch.
                  "Ready" is arrival for a text request and the end of the
                  encode stage for an image request.
      prefill_ms  first admission -> first generated token (includes any time
                  preempted before the first token).
      decode_ms   first generated token -> finished.
    """
    mm = getattr(req, "mm", None)
    ready = (mm.ready_at if mm is not None and mm.ready_at else req.arrival_time)
    admitted = getattr(req, "admitted_at", 0.0)
    first = getattr(req, "first_token_at", 0.0)
    return {
        "queue_ms": _ms(ready, admitted),
        "prefill_ms": _ms(admitted, first),
        "decode_ms": _ms(first, getattr(req, "finished_at", 0.0)),
    }


def _mm_report(req: SchedRequest) -> dict[str, Any] | None:
    """The `mm` object of an image request's response; None for a text request."""
    mm = getattr(req, "mm", None)
    images = getattr(req, "images", None)
    if mm is None or images is None:
        return None
    t = _stage_timings(req)
    return {
        "images": getattr(req, "mm_image_parts", len(images)),
        "distinct_images": len(images),
        "tiles": sum(im.n_tiles for im in images),
        "image_tokens": sum(1 for tok in req.prompt_ids if tok < 0),
        "image_cache_hits": mm.hits,
        "image_cache_misses": mm.misses,
        "image_cache_coalesced": mm.coalesced,
        "lazy_skips": mm.lazy_skips,
        "tiles_encoded": mm.tiles_encoded,
        "inspect_ms": round(getattr(req, "mm_inspect_s", 0.0) * 1e3, 3),
        "preprocess_ms": round(mm.preprocess_s * 1e3, 3),
        "encode_wait_ms": round(mm.encode_wait_s * 1e3, 3),
        "encode_ms": round(mm.encode_s * 1e3, 3),
        "encode_stage_ms": _ms(mm.enqueued_at, mm.ready_at),
        "queue_ms": t["queue_ms"],
        "prefill_ms": t["prefill_ms"],
        "decode_ms": t["decode_ms"],
    }


def _usage(req: SchedRequest, completion_tokens: int, details: bool = True) -> dict[str, Any]:
    """
    OpenAI's `usage`. `prompt_tokens_details.cached_tokens` is how many prompt
    positions were served from the prefix cache at first admission.

    The streaming usage chunk always carries the details. The non-streaming
    body adds them only when there is something to say (a cache hit, or an
    image request), so a plain text response keeps the exact three-field shape
    it has always had.
    """
    n_prompt = len(req.prompt_ids)
    out: dict[str, Any] = {
        "prompt_tokens": n_prompt,
        "completion_tokens": completion_tokens,
        "total_tokens": n_prompt + completion_tokens,
    }
    cached = int(getattr(req, "prefix_cached_tokens", 0))
    if details or cached or getattr(req, "images", None) is not None:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    return out


def _has_image_part(body: ChatCompletionRequest) -> bool:
    for msg in body.messages:
        if not isinstance(msg.content, str):
            for part in msg.content:
                if part.type != "text":
                    return True
    return False


def _text_of(content: str | list[ContentPart]) -> str:
    """A message's text. Text parts are joined with nothing between them, as
    the chat template does."""
    if isinstance(content, str):
        return content
    return "".join(part.text or "" for part in content)


def _bad_request(message: str, status: int = 400,
                 kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"type": kind, "message": message}})


# ---------------------------------------------------------------------------
# The app factory
# ---------------------------------------------------------------------------


def create_app(
    scheduler: Any,
    tokenizer: ChatTokenizer,
    config: ServerConfig | None = None,
    metrics: ServerMetrics | None = None,
    multimodal: Any = None,
) -> FastAPI:
    """
    Build the ASGI app around an ALREADY-CONSTRUCTED scheduler and tokenizer.

    `multimodal` is a `serving.server.multimodal.MultimodalRuntime`, or None for
    a text-only server, which then answers any image part with a 400.

    Injection rather than construction is what makes this file testable: a fake
    scheduler and a fake tokenizer exercise every path in `tests/test_server.py`
    on CPU with no weights, and the real wiring lives in `build_default_app`
    where it can be nothing but wiring.

    `scheduler` must provide `add_request(Request) -> bool`, `cancel(str) -> bool`,
    `step()`, `has_work`, `snapshot()` and `allocator` — the surface of
    `serving/scheduler/scheduler.Scheduler`, structurally rather than nominally
    so a test double does not have to subclass it.
    """
    cfg = config or ServerConfig()
    m = metrics or ServerMetrics()
    guard = CudaGuard(every_n_steps=cfg.cuda_check_every_n_steps)
    loop = SchedulerLoop(scheduler, m, idle_sleep_s=cfg.idle_sleep_s, cuda_guard=guard)
    ids = itertools.count()
    # Stop ids are per model: the scheduler's config carries the profile's. A
    # test double without one gets the Llama 3 defaults.
    stop_ids = getattr(getattr(scheduler, "config", None), "stop_ids", EOS_IDS)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        loop.ensure_started()
        try:
            yield
        finally:
            await loop.aclose()

    app = FastAPI(title="llm serving layer — replica", lifespan=lifespan)
    app.state.scheduler = scheduler
    app.state.scheduler_loop = loop
    app.state.tokenizer = tokenizer
    app.state.metrics = m
    app.state.config = cfg
    app.state.cuda_guard = guard
    app.state.multimodal = multimodal
    mm_rt = multimodal
    if mm_rt is not None and not hasattr(tokenizer, "encode_text"):
        raise TypeError(
            "a multimodal server needs a tokenizer with encode_text(text) -> ids "
            "(plain tokenization, no special tokens): image prompts are built "
            "from pieces around each image")
    mm_tasks: set[asyncio.Task] = set()      # late-preprocess tasks, kept alive

    # -- images: everything before admission ---------------------------------

    async def _prepare_images(body: ChatCompletionRequest) -> dict[str, Any] | JSONResponse:
        """
        Turn a request with image parts into a prompt of virtual ids plus the
        scheduler's image records. See serving/server/multimodal.py for the
        stages. Returns a 4xx response for anything wrong with the input.
        """
        from serving.multimodal import prompt as mm_prompt
        from serving.scheduler.encode_stage import RequestImage
        from serving.server.multimodal import (
            ImageRequestError,
            decode_data_url,
            requested_longest_edge,
        )

        if mm_rt is None:
            return _bad_request(
                "this server does not accept images: the model it serves has no "
                "vision encoder loaded", kind="unsupported")
        if not getattr(getattr(scheduler, "executor", None), "supports_images", True):
            return _bad_request(
                "image requests are not supported on a tensor-parallel server",
                kind="unsupported")
        aloop = asyncio.get_running_loop()
        cfg_mm = mm_rt.config
        try:
            edge = requested_longest_edge(body.longest_edge, body.mm_processor_kwargs)
            mm_rt.settings_for(edge)

            # parse (event loop): data URLs -> bytes, in prompt order
            blobs: list[bytes] = []
            layout: list[tuple[str, list[Any]]] = []
            for msg in body.messages:
                if isinstance(msg.content, str):
                    layout.append((msg.role, [msg.content]))
                    continue
                parts: list[Any] = []
                for part in msg.content:
                    if part.type == "text":
                        if part.text is None:
                            raise ImageRequestError("a text part needs a \"text\" field")
                        parts.append(part.text)
                    elif part.type == "image_url":
                        if part.image_url is None:
                            raise ImageRequestError(
                                "an image_url part needs an \"image_url\" field")
                        url = (part.image_url if isinstance(part.image_url, str)
                               else part.image_url.url)
                        if len(blobs) >= cfg_mm.max_images_per_request:
                            raise ImageRequestError(
                                f"at most {cfg_mm.max_images_per_request} image(s) per "
                                "request")
                        blobs.append(decode_data_url(url, cfg_mm.max_image_bytes))
                        parts.append(len(blobs) - 1)       # placeholder: blob number
                    else:
                        raise ImageRequestError(
                            f"unsupported content part type {part.type!r}; this server "
                            "accepts \"text\" and \"image_url\"")
                layout.append((msg.role, parts))

            # inspect (thread pool): header, tile grid, hash
            t0 = time.perf_counter()
            infos = await aloop.run_in_executor(
                mm_rt.pool, lambda: [mm_rt.inspect(b, edge) for b in blobs])
            inspect_s = time.perf_counter() - t0
            mm_rt.stats["inspected"] += len(infos)

            # One record per DISTINCT image; the same file twice is one encode.
            distinct: dict[int, int] = {}
            order: list[int] = []                           # blob number -> distinct index
            for info in infos:
                order.append(distinct.setdefault(info.key, len(distinct)))
            first_blob = {d: b for b, d in reversed(list(enumerate(order)))}
            messages = [
                (role, [mm_prompt.ImagePart(order[p]) if isinstance(p, int) else p
                        for p in parts])
                for role, parts in layout
            ]
            uniq = [infos[first_blob[d]] for d in range(len(distinct))]
            prompt_ids = mm_prompt.build_chat_virtual_ids(
                messages, [(i.grid, i.key) for i in uniq], tokenizer.encode_text)
        except ImageRequestError as e:
            mm_rt.stats["rejected"] += 1
            return _bad_request(str(e), status=e.status)
        except ValueError as e:
            mm_rt.stats["rejected"] += 1
            return _bad_request(str(e))

        if len(prompt_ids) > cfg.max_prompt_tokens:
            mm_rt.stats["rejected"] += 1
            return _bad_request(
                f"prompt is {len(prompt_ids)} tokens "
                f"({sum(i.image_tokens for i in uniq)} of them image positions); "
                f"cap is {cfg.max_prompt_tokens}", status=413)

        # preprocess (thread pool), only for images that will have to be encoded
        stage = getattr(scheduler, "encode_stage", None)
        images: list[Any] = []
        preprocess_s = 0.0
        sources: dict[int, tuple[bytes, Any]] = {}
        try:
            for d, info in enumerate(uniq):
                data = blobs[first_blob[d]]
                sources[info.key] = (data, info)
                pixels = None
                if stage is None or stage.needs_pixels(info.key, prompt_ids):
                    pixels, secs = await aloop.run_in_executor(
                        mm_rt.pool, mm_rt.preprocess, data, info)
                    preprocess_s += secs
                    mm_rt.stats["preprocessed"] += 1
                    mm_rt.stats["preprocess_seconds"] += secs
                else:
                    mm_rt.stats["preprocess_skipped"] += 1
                images.append(RequestImage(
                    key=info.key, n_tiles=info.n_tiles, pixel_values=pixels,
                    tokens_per_tile=cfg_mm.tokens_per_tile))
        except ImageRequestError as e:
            mm_rt.stats["rejected"] += 1
            return _bad_request(str(e), status=e.status)

        def on_need_pixels(req: SchedRequest, im: Any) -> None:
            """The scheduler found it must encode an image whose preprocessing
            was skipped. Do it now, in the pool, and hand the pixels over."""
            mm_rt.stats["late_preprocess"] += 1
            data, info = sources[im.key]

            async def late() -> None:
                try:
                    pixels, secs = await asyncio.get_running_loop().run_in_executor(
                        mm_rt.pool, mm_rt.preprocess, data, info)
                except Exception as exc:  # noqa: BLE001 — reported through the request
                    scheduler.fail_request(
                        req.request_id, f"image preprocessing failed: {exc}")
                    return
                mm_rt.stats["preprocessed"] += 1
                mm_rt.stats["preprocess_seconds"] += secs
                if req.mm is not None:
                    req.mm.preprocess_s += secs
                scheduler.provide_pixels(req.request_id, im.key, pixels)

            task = asyncio.get_running_loop().create_task(late())
            mm_tasks.add(task)
            task.add_done_callback(mm_tasks.discard)

        return {"prompt_ids": prompt_ids, "images": images, "preprocess_s": preprocess_s,
                "inspect_s": inspect_s, "image_parts": len(blobs),
                "on_need_pixels": on_need_pixels}

    # -- admission ----------------------------------------------------------

    def _admit(
        body: ChatCompletionRequest, prepared: dict[str, Any] | None = None,
    ) -> tuple[SchedRequest, _Stream] | JSONResponse:
        if loop.fatal_kind is not None:
            # Nothing will ever step this request: answer now, so the router
            # quarantines this replica instead of the client timing out.
            return JSONResponse(
                status_code=503,
                content={"error": {"type": "replica_unavailable",
                                   "message": f"replica stopped: {loop.last_error}"}},
            )
        if prepared is not None:
            prompt_ids = prepared["prompt_ids"]
        elif _has_image_part(body):
            # Only /v1/chat/completions prepares images. The prefill/decode-split
            # endpoints land here with an image part and are refused.
            return _bad_request(
                "image requests are not supported on this endpoint "
                "(prefill/decode disaggregation is text-only)", kind="unsupported")
        else:
            prompt_ids = tokenizer.encode_chat(
                [{"role": msg.role, "content": _text_of(msg.content)}
                 for msg in body.messages]
            )
        if not prompt_ids:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error",
                                   "message": "messages tokenized to zero tokens"}},
            )
        if len(prompt_ids) > cfg.max_prompt_tokens:
            return JSONResponse(
                status_code=413,
                content={"error": {"type": "invalid_request_error",
                                   "message": f"prompt is {len(prompt_ids)} tokens; "
                                              f"cap is {cfg.max_prompt_tokens}"}},
            )

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}-{next(ids)}"
        stream = _Stream()
        req = SchedRequest(
            request_id=request_id,
            prompt_ids=prompt_ids,
            max_tokens=min(body.max_tokens, cfg.max_tokens_cap),
            ignore_eos=body.ignore_eos,
            sampling=SamplingParams(temperature=body.temperature, top_p=body.top_p,
                                    top_k=body.top_k, seed=body.seed),
            arrival_time=time.perf_counter(),
            on_token=stream.on_token,
            on_finish=stream.on_finish,
            session_id=body.session_id,
            session_returns=body.session_returns and body.session_id is not None,
            expected_wait_s=body.expected_wait_s,
            tool=body.tool,
        )
        if prepared is not None:
            from serving.scheduler.encode_stage import ImageTimings

            req.images = prepared["images"]
            req.on_need_pixels = prepared["on_need_pixels"]
            req.mm = ImageTimings(preprocess_s=prepared["preprocess_s"])
            req.mm_image_parts = prepared["image_parts"]
            req.mm_inspect_s = prepared["inspect_s"]

        m.requests_received += 1
        m.prompt_tokens_total += len(prompt_ids)

        try:
            accepted = scheduler.add_request(req)
        except ValueError as exc:
            # Not load: a request this server cannot run (see
            # Scheduler._add_image_request).
            return _bad_request(str(exc), kind="unsupported")
        if not accepted:
            # LOAD SHEDDING, and it is an answer rather than a failure. Queueing
            # without bound under overload converts a throughput problem into an
            # unbounded latency problem in which EVERY request misses its SLO;
            # shedding keeps the served fraction servable. 429 (not 503) because
            # the condition is per-replica queue depth and a router should retry
            # elsewhere immediately.
            m.requests_shed_429 += 1
            return JSONResponse(
                status_code=429,
                headers={"retry-after": "1"},
                content={"error": {
                    "type": "queue_full",
                    "message": req.error or "scheduler queue is full; request was shed",
                    "scheduler": scheduler.snapshot(),
                }},
            )

        loop.register(request_id, stream)
        return req, stream

    # -- streaming ----------------------------------------------------------

    def _observe_stages(req: SchedRequest) -> None:
        """Feed the per-stage histograms. Once per completed request."""
        t = _stage_timings(req)
        if t["prefill_ms"] is not None:
            m.observe("prefill_server_ms", t["prefill_ms"])
        if t["decode_ms"] is not None:
            m.observe("decode_server_ms", t["decode_ms"])
        mm = getattr(req, "mm", None)
        if mm is not None:
            m.observe("mm_preprocess_ms", mm.preprocess_s * 1e3)
            m.observe("mm_encode_wait_ms", mm.encode_wait_s * 1e3)
            m.observe("mm_encode_ms", mm.encode_s * 1e3)

    async def _sse_stream(
        raw_request: Request, req: SchedRequest, stream: _Stream,
        include_usage: bool = False,
    ) -> AsyncGenerator[str, None]:
        completion_id = req.request_id
        created = int(time.time())
        done = False
        n_completion = 0
        # Server-side latency observation. Anchored on `req.arrival_time`, which
        # is when this process first saw the request — NOT the client's intended
        # dispatch. The two differ by exactly the interval coordinated omission
        # hides (R1), which is why these feed histograms named `*_from_arrival`
        # and never the registered ttft_ms / e2e_ms (R16).
        last_content_at: float | None = None
        try:
            # Role chunk first, OpenAI-style. It carries NO content, which is
            # exactly why bench/loadgen.py times TTFT to the first non-empty
            # `delta.content` and not to the first chunk (BENCHMARK_METHODOLOGY
            # §2): timing to this would report a TTFT of roughly zero for every
            # request and the number would be pure fiction.
            yield _chunk(completion_id, created, cfg.model_id, {"role": "assistant"}, None)

            while True:
                if await _is_disconnected(raw_request):
                    break
                try:
                    kind, payload = await asyncio.wait_for(
                        stream.queue.get(), timeout=cfg.disconnect_poll_s
                    )
                except TimeoutError:
                    continue

                if kind == "token":
                    token_id = int(payload)
                    if token_id in stop_ids:
                        # The stop token is a control signal, not output. The
                        # terminal chunk carries `finish_reason` instead.
                        continue
                    n_completion += 1
                    text = tokenizer.decode([token_id])
                    if not text:
                        # A special token that detokenizes to "". The engine
                        # emitted a chunk for it anyway (engine/server.py:70-78);
                        # doing so publishes an SSE event carrying no information
                        # whose only effect is to mislead any client that times to
                        # the first chunk. Counted, not emitted.
                        m.empty_detokenizations_total += 1
                        continue
                    m.output_tokens_total += 1
                    now = time.perf_counter()
                    if last_content_at is None:
                        m.observe("ttft_from_arrival_ms",
                                  (now - req.arrival_time) * 1e3)
                    else:
                        m.observe("itl_server_ms", (now - last_content_at) * 1e3)
                    last_content_at = now
                    yield _chunk(completion_id, created, cfg.model_id, {"content": text}, None)

                elif kind == "error":
                    m.requests_failed += 1
                    done = True
                    yield _chunk(completion_id, created, cfg.model_id, {}, "error")
                    yield "data: [DONE]\n\n"
                    return

                else:  # "finish"
                    finished: SchedRequest = payload
                    done = True
                    reason = _finish_reason(finished)
                    if reason == "cancelled":
                        m.requests_cancelled += 1
                    elif reason == "error":
                        # A scheduler-side failure retired through the normal
                        # finish path. Counting it as completed, and sending no
                        # error text, made it look like an empty success to any
                        # client that ignores finish_reason (F-007).
                        m.requests_failed += 1
                        yield "data: " + json.dumps({"error": {
                            "type": "scheduler_error",
                            "message": finished.error or "request failed in the scheduler",
                        }}) + "\n\n"
                    else:
                        m.requests_completed += 1
                        m.observe("e2e_from_arrival_ms",
                                  (time.perf_counter() - req.arrival_time) * 1e3)
                        _observe_stages(finished)
                    yield _chunk(completion_id, created, cfg.model_id, {}, reason)
                    if include_usage and reason not in ("cancelled", "error"):
                        # OpenAI's usage chunk: `choices` is empty, so a client
                        # that only reads deltas skips it. `timings` and `mm`
                        # are this server's additions, next to `usage`.
                        final: dict[str, Any] = {
                            "id": completion_id, "object": "chat.completion.chunk",
                            "created": created, "model": cfg.model_id, "choices": [],
                            "usage": _usage(finished, n_completion),
                            "timings": _stage_timings(finished),
                        }
                        report = _mm_report(finished)
                        if report is not None:
                            final["mm"] = report
                        yield f"data: {json.dumps(final)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
        finally:
            # THE LEAK GUARD. Reached on normal completion, on the polled
            # disconnect above, and on GeneratorExit / CancelledError when the
            # ASGI server tears this response down — which is the path that
            # actually fires under uvicorn, because Starlette's StreamingResponse
            # cancels the streaming task when it sees http.disconnect. Only one of
            # the three needs to work for the blocks to come back; handling all
            # three is why a disconnect-heavy workload does not drain the pool.
            loop.unregister(req.request_id)
            if not done:
                scheduler.cancel(req.request_id)
                m.requests_cancelled += 1

    # -- routes -------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, raw_request: Request):
        loop.ensure_started()
        if _has_image_part(body):
            prepared = await _prepare_images(body)
            if isinstance(prepared, JSONResponse):
                return prepared
            admitted = _admit(body, prepared)
        else:
            admitted = _admit(body)
        if isinstance(admitted, JSONResponse):
            return admitted
        req, stream = admitted

        if body.stream:
            m.requests_streaming += 1
            include_usage = bool((body.stream_options or {}).get("include_usage"))
            return StreamingResponse(
                _sse_stream(raw_request, req, stream, include_usage),
                media_type="text/event-stream",
                headers={
                    "cache-control": "no-cache",
                    # Told to every proxy in the path: buffering an SSE stream
                    # turns per-token latency into per-response latency and would
                    # silently invalidate every ITL number measured through it.
                    "x-accel-buffering": "no",
                    "connection": "keep-alive",
                },
            )

        return await _collect(raw_request, req, stream, body.return_token_ids)

    async def _collect(raw_request: Request, req: SchedRequest, stream: _Stream,
                       body_return_ids: bool = False):
        """
        Non-streaming: await the whole generation, then answer once.

        Still fully cooperative — the await is on the queue, so the loop runs
        every other request's work while this one accumulates. The disconnect
        poll is kept because a non-streaming client that goes away is exactly as
        capable of leaking blocks as a streaming one, and it has no chunk
        boundary at which anyone would otherwise notice.
        """
        token_ids: list[int] = []
        finished: SchedRequest | None = None
        try:
            while True:
                if await _is_disconnected(raw_request):
                    scheduler.cancel(req.request_id)
                    m.requests_cancelled += 1
                    return Response(status_code=499)
                try:
                    kind, payload = await asyncio.wait_for(
                        stream.queue.get(), timeout=cfg.disconnect_poll_s
                    )
                except TimeoutError:
                    continue
                if kind == "token":
                    if int(payload) not in stop_ids:
                        token_ids.append(int(payload))
                elif kind == "error":
                    m.requests_failed += 1
                    return JSONResponse(
                        status_code=500,
                        content={"error": {"type": "scheduler_error", "message": str(payload)}},
                    )
                else:
                    finished = payload
                    break
        except asyncio.CancelledError:
            scheduler.cancel(req.request_id)
            m.requests_cancelled += 1
            raise
        finally:
            loop.unregister(req.request_id)

        # Decoded as ONE sequence rather than token by token: BPE pieces
        # reassemble correctly across token boundaries this way, which per-token
        # decoding cannot guarantee. The streaming path pays that cost because it
        # has no choice; this one does not have to.
        if finished is not None and _finish_reason(finished) == "error":
            m.requests_failed += 1
            return JSONResponse(
                status_code=500,
                content={"error": {"type": "scheduler_error",
                                   "message": finished.error or "request failed in the scheduler"}},
            )
        text = tokenizer.decode(token_ids)
        m.output_tokens_total += len(token_ids)
        m.requests_completed += 1
        extra: dict[str, Any] = {}
        ids_field: dict[str, Any] = {}
        if body_return_ids:
            ids_field["token_ids"] = [int(t) for t in req.output_ids]
        if finished is not None:
            _observe_stages(finished)
            extra["timings"] = _stage_timings(finished)
            report = _mm_report(finished)
            if report is not None:
                extra["mm"] = report
        return {
            "id": req.request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": cfg.model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": _finish_reason(finished) if finished else "stop",
                **ids_field,
            }],
            "usage": _usage(req, len(token_ids), details=False),
            **extra,
        }

    # -- disaggregated prefill/decode (Phase 1B) --------------------------------
    #
    # A replica can play either role; the proxy (serving/pd/proxy.py) decides.
    # Prefill: run the prompt, emit one token, hold the KV under a lease.
    # Decode: pull that KV, continue generating. See serving/pd/connector.py.

    import socket as _socket

    pd_peer_id = f"{_socket.gethostname()}:{os.getpid()}:{id(scheduler)}"
    pd_peer_handles: dict[str, Any] = {}

    def _pd_layout():
        from serving.pd.connector import layout_of

        return layout_of(scheduler.backend, scheduler.allocator.block_size)

    @app.post("/v1/pd/prefill")
    async def pd_prefill(body: PDPrefillRequest, raw_request: Request):
        loop.ensure_started()
        admitted = _admit(body)
        if isinstance(admitted, JSONResponse):
            return admitted
        req, stream = admitted
        req.max_tokens = 1
        req.export_kv_s = body.kv_lease_s
        first: int | None = None
        finished: SchedRequest | None = None
        try:
            while finished is None:
                kind, payload = await stream.queue.get()
                if kind == "token":
                    first = int(payload)
                elif kind == "error":
                    m.requests_failed += 1
                    return JSONResponse(status_code=500, content={"error": {
                        "type": "scheduler_error", "message": str(payload)}})
                else:
                    finished = payload
        finally:
            loop.unregister(req.request_id)
        if first is None or _finish_reason(finished) == "error":
            if req.lease_id:
                scheduler.release_lease(req.lease_id)
            m.requests_failed += 1
            return JSONResponse(status_code=500, content={"error": {
                "type": "scheduler_error", "message": finished.error or "prefill failed"}})
        m.requests_completed += 1
        lease = scheduler.leases.get(req.lease_id or "")
        kv = None
        done = (first in stop_ids and not body.ignore_eos) or body.max_tokens <= 1
        if lease is not None and done:
            scheduler.release_lease(lease.lease_id)          # nothing left to decode
        elif lease is not None:
            from serving.pd.connector import KVSourceDesc

            kv = KVSourceDesc(
                lease_id=lease.lease_id, block_ids=list(lease.blocks.block_ids),
                num_tokens=lease.num_tokens, layout=_pd_layout().as_dict(),
                transport=body.kv_transport,
                endpoint=str(raw_request.base_url).rstrip("/"),
                expires_in_s=body.kv_lease_s, peer_id=pd_peer_id,
            ).as_dict()
        return {
            "id": req.request_id,
            "prompt_ids": req.prompt_ids,
            "first_token": first,
            "first_text": "" if first in stop_ids else tokenizer.decode([first]),
            "finished": done,
            "finish_reason": ("stop" if first in stop_ids and not body.ignore_eos
                              else "length") if done else None,
            "kv": kv,
        }

    @app.get("/v1/pd/ipc")
    async def pd_ipc():
        """This replica's KV pool as CUDA IPC handles (same-node peers only)."""
        import base64
        import pickle

        from serving.pd.connector import export_ipc_handles

        if not scheduler.backend.k_pool[0].is_cuda:
            return JSONResponse(status_code=409, content={"error": {
                "type": "unsupported", "message": "KV pool is not on a CUDA device"}})
        blob = pickle.dumps(export_ipc_handles(scheduler.backend))
        return {"peer_id": pd_peer_id, "handles": base64.b64encode(blob).decode()}

    @app.get("/v1/pd/kv/{lease_id}")
    async def pd_kv(lease_id: str):
        """Host-staged transport: the leased blocks' KV as bytes."""
        from serving.pd.connector import gather_to_host, pack_host_kv

        lease = scheduler.leases.get(lease_id)
        if lease is None:
            return JSONResponse(status_code=410, content={"error": {
                "type": "lease_gone", "message": f"{lease_id} released or expired"}})
        # Off the event loop: the engine loop is a task on this same loop, so a
        # ~250 MB gather + torch.save here stalled every decode step (job
        # 17144372: pd_host TPOT 660 ms against 27 ms for pd_ipc).
        block_ids = list(lease.blocks.block_ids)
        t0 = time.perf_counter()
        data = await asyncio.to_thread(
            lambda: pack_host_kv(gather_to_host(scheduler.backend, block_ids)))
        _pd_time("pack_ms", t0)
        return Response(content=data, media_type="application/octet-stream")

    @app.post("/v1/pd/release/{lease_id}")
    async def pd_release(lease_id: str):
        return {"released": scheduler.release_lease(lease_id)}

    # Host-staged transfers cost host RAM three times over while in flight (HTTP
    # body, torch.load buffer, tensors). Job 17138567 was OOM-killed at 180 GB
    # because every /pd/decode downloaded its payload BEFORE the queue's byte
    # budget was checked. Now the budget is checked on the descriptor, bytes
    # in flight are counted, and only a few downloads run at once.
    pd_host_state = {"inflight_bytes": 0}
    # Where a host handoff spends its time (job 17157096: 38 s per handoff on
    # average, with healthy 26 ms decode steps, so the time is outside the step).
    pd_timing: dict[str, float] = {}

    def _pd_time(key: str, t0: float, t_end: float | None = None) -> None:
        end = time.perf_counter() if t_end is None else t_end
        pd_timing[key] = pd_timing.get(key, 0.0) + 1e3 * (end - t0)
        pd_timing[key.replace("_ms", "_n")] = pd_timing.get(key.replace("_ms", "_n"), 0) + 1
    pd_host_fetches = asyncio.Semaphore(int(os.environ.get("SERVING_PD_HOST_FETCHES", "4")))

    def _pd_sync_get():
        """A blocking GET returning bytes, for downloads on a worker thread, or
        None to download on the event loop. SERVING_PD_HOST_DOWNLOAD=loop forces
        the old path. Tests that inject an async client may inject a sync getter
        too (app.state.pd_sync_get); without one they keep the loop path."""
        if os.environ.get("SERVING_PD_HOST_DOWNLOAD", "thread") == "loop":
            return None
        injected = getattr(app.state, "pd_sync_get", None)
        if injected is not None:
            return injected
        if getattr(app.state, "pd_client_factory", None) is not None:
            return None
        if "client" not in pd_sync_state:
            import httpx

            pd_sync_state["client"] = httpx.Client(timeout=60.0)
        c = pd_sync_state["client"]

        def get(url: str) -> bytes:
            r = c.get(url)
            r.raise_for_status()
            return r.content
        return get

    pd_sync_state: dict = {}

    def _pd_host_bytes(desc) -> int:
        lay = desc.layout
        itemsize = {"float16": 2, "bfloat16": 2, "float32": 4}.get(str(lay.get("dtype")), 2)
        return (2 * int(lay["num_layers"]) * len(desc.block_ids) * int(lay["block_size"])
                * int(lay["n_kv_heads"]) * int(lay["head_dim"]) * itemsize)

    async def _pd_fetch_source(desc, client):
        """Resolve a KVSourceDesc into a connector payload this replica can inject."""
        from serving.pd.connector import IpcKV, check_compatible, unpack_host_kv

        check_compatible(desc.layout, _pd_layout(), desc.num_tokens, len(desc.block_ids))
        if desc.transport == "host":
            t0 = time.perf_counter()
            async with pd_host_fetches:
                _pd_time("fetch_slot_wait_ms", t0)
                url = f"{desc.endpoint}/v1/pd/kv/{desc.lease_id}"
                sync_get = _pd_sync_get()
                if sync_get is not None:
                    # Download and unpack on a worker thread with a blocking
                    # client. On the event loop, body bytes only move between
                    # engine steps: job 17164653 measured 8.6 s per 259 MB
                    # download against ~0.6 s for the same transfer in isolation.
                    def _fetch():
                        t1 = time.perf_counter()
                        data = sync_get(url)
                        t2 = time.perf_counter()
                        out = unpack_host_kv(data)
                        return out, t1, t2
                    kv, t1, t2 = await asyncio.to_thread(_fetch)
                    _pd_time("download_ms", t1, t2)
                    _pd_time("unpack_ms", t2)
                    pd_timing["threaded_n"] = pd_timing.get("threaded_n", 0) + 1
                else:
                    t1 = time.perf_counter()
                    r = await client.get(url)
                    r.raise_for_status()
                    payload = r.content
                    del r
                    _pd_time("download_ms", t1)
                    t2 = time.perf_counter()
                    kv = await asyncio.to_thread(unpack_host_kv, payload)   # off the engine's loop
                    del payload
                    _pd_time("unpack_ms", t2)
            return kv, True                                   # bytes in hand: release now
        if desc.transport == "cuda_ipc":
            if desc.peer_id not in pd_peer_handles:
                import base64
                import pickle

                r = await client.get(f"{desc.endpoint}/v1/pd/ipc")
                r.raise_for_status()
                d = r.json()
                pd_peer_handles[desc.peer_id] = pickle.loads(base64.b64decode(d["handles"]))
            conn = scheduler.executor.kv_connector
            if conn is None:
                from serving.pd.connector import KVConnector

                conn = scheduler.executor.kv_connector = KVConnector()
            conn.map_peer(desc.peer_id, pd_peer_handles[desc.peer_id])
            return IpcKV(desc.peer_id, list(desc.block_ids)), False
        raise ValueError(f"unknown KV transport {desc.transport!r}")

    @app.post("/v1/pd/decode")
    async def pd_decode(body: PDDecodeRequest, raw_request: Request):
        import httpx

        from serving.pd.connector import KVSourceDesc

        loop.ensure_started()
        if min(body.prompt_ids) < 0:
            return _bad_request(
                "prompt_ids holds an image position (a negative id); image requests "
                "are not supported with prefill/decode disaggregation",
                kind="unsupported")
        desc = KVSourceDesc.from_dict(body.kv)
        factory = getattr(app.state, "pd_client_factory", None)
        client = factory() if factory else httpx.AsyncClient(timeout=30.0)
        reserved = 0
        if desc.transport == "host":
            need = _pd_host_bytes(desc)
            budget = scheduler.config.max_injecting_host_bytes
            if (scheduler.injecting_host_bytes + pd_host_state["inflight_bytes"] + need
                    > budget):
                # Shed BEFORE downloading. The lease is left to expire on the
                # prefill side; a 429 tells the proxy to back off.
                await client.aclose()
                m.requests_shed_429 += 1
                return JSONResponse(status_code=429, headers={"retry-after": "1"},
                                    content={"error": {"type": "queue_full",
                                                       "message": "decode host budget full"}})
            reserved = need
            pd_host_state["inflight_bytes"] += need
        try:
            source, release_now = await _pd_fetch_source(desc, client)
        except Exception as exc:  # noqa: BLE001 — every failure here is the client's 4xx/5xx
            pd_host_state["inflight_bytes"] -= reserved
            await client.aclose()
            return JSONResponse(status_code=502, content={"error": {
                "type": "kv_transfer_failed", "message": f"{type(exc).__name__}: {exc}"}})
        # From here the bytes are counted by the scheduler's injecting queue.
        pd_host_state["inflight_bytes"] -= reserved

        async def _release():
            try:
                await client.post(f"{desc.endpoint}/v1/pd/release/{desc.lease_id}")
            except httpx.HTTPError:
                pass            # prefill gone (e.g. arm shutdown): the lease expires anyway
            finally:
                await client.aclose()

        if release_now:
            asyncio.get_running_loop().create_task(_release())

        request_id = f"pdcmpl-{uuid.uuid4().hex[:12]}-{next(ids)}"
        stream = _Stream()
        req = SchedRequest(
            request_id=request_id, prompt_ids=list(body.prompt_ids),
            max_tokens=min(body.max_tokens, cfg.max_tokens_cap), ignore_eos=body.ignore_eos,
            sampling=SamplingParams(temperature=body.temperature, top_p=body.top_p,
                                    top_k=body.top_k, seed=body.seed),
            arrival_time=time.perf_counter(), on_token=stream.on_token,
            on_finish=stream.on_finish, kv_source=source,
        )
        t_queued = time.perf_counter()

        def _on_injected(_r) -> None:
            _pd_time("inject_wait_ms", t_queued)
            if not release_now:
                asyncio.get_running_loop().create_task(_release())
        req.on_injected = _on_injected
        m.requests_received += 1
        if not scheduler.add_prefilled(req, body.first_token):
            m.requests_shed_429 += 1
            if not release_now:
                await _release()
            return JSONResponse(status_code=429, headers={"retry-after": "1"},
                                content={"error": {"type": "queue_full",
                                                   "message": "decode queue is full"}})
        loop.register(request_id, stream)
        if body.stream:
            m.requests_streaming += 1
            return StreamingResponse(_sse_stream(raw_request, req, stream),
                                     media_type="text/event-stream",
                                     headers={"cache-control": "no-cache",
                                              "x-accel-buffering": "no"})
        return await _collect(raw_request, req, stream)

    def _image_cache_section() -> dict[str, Any] | None:
        cache = getattr(scheduler, "image_cache", None)
        if cache is None:
            return None
        st = cache.stats()
        return {
            "enabled": cache.enabled,
            "hits_total": st.hits,
            "misses_total": st.misses,
            "coalesced_total": st.coalesced,
            "inserts_total": st.inserts,
            "evictions_total": st.evictions,
            "evicted_bytes_total": st.evicted_bytes,
            "rejected_too_large_total": st.rejected_too_large,
            "rejected_pinned_full_total": st.rejected_pinned_full,
            "bytes_used": st.bytes_used,
            "bytes_budget": st.budget_bytes,
            "bytes_pinned": st.bytes_pinned,
            "entries": st.entries,
            "pinned_entries": st.pinned_entries,
            "in_flight": st.in_flight,
        }

    def _multimodal_section() -> dict[str, Any] | None:
        """The `multimodal` part of /metrics; None on a server with no image path."""
        stage = getattr(scheduler, "encode_stage", None)
        if mm_rt is None and (stage is None or not stage.seen):
            return None
        out: dict[str, Any] = {}
        if stage is not None:
            snap = stage.snapshot()
            out.update(snap)
            out["requests_encoding"] = snap["encoding"]
        if mm_rt is not None:
            out["preprocess"] = mm_rt.snapshot()
        out["image_cache"] = _image_cache_section()
        return out

    def _multimodal_capabilities() -> Any:
        if mm_rt is None:
            return False
        sc = getattr(scheduler, "config", None)
        cache = getattr(scheduler, "image_cache", None)
        return {
            "images": True,
            "max_images_per_request": mm_rt.config.max_images_per_request,
            "max_image_bytes": mm_rt.config.max_image_bytes,
            "default_longest_edge": mm_rt.settings.longest_edge,
            "max_encode_tiles_per_step": getattr(sc, "max_encode_tiles_per_step", 0),
            "max_encode_ahead_tokens": getattr(sc, "max_encode_ahead_tokens", 0),
            "image_cache_bytes": getattr(cache, "budget_bytes", 0),
            "lazy_image_encode": getattr(sc, "lazy_image_encode", False),
        }

    @app.get("/health")
    async def health():
        """
        Liveness plus the scheduler snapshot a router needs to make a decision.

        503 when the scheduler task is dead, because a replica whose loop has
        stopped still accepts TCP connections and still returns 200 to a naive
        health check while every request hangs forever. "Healthy" and "able to
        make progress" are different properties and only one of them is worth
        checking (docs/ARCHITECTURE.md §9.3, step 5).
        """
        loop.ensure_started()
        ok = loop.running and loop.healthy
        payload = {
            "status": "ok" if ok else "unhealthy",
            "uptime_s": m.uptime_s,
            "model": cfg.model_id,
            # THE ROUTER'S QUARANTINE SIGNAL (R10). A poisoned CUDA context is
            # not recoverable in-process, so this replica is finished: `fatal`
            # says so explicitly, in a machine-readable field, rather than
            # leaving a router to infer it from a 503 that might be transient.
            # `restart_required` is the distinction that matters — retrying into
            # this replica cannot succeed, and draining it cannot fix it.
            "fatal": None if ok and loop.fatal_kind is None else {
                "kind": loop.fatal_kind,
                "error": loop.last_error,
                "restart_required": loop.fatal_kind is not None,
                "quarantine": loop.fatal_kind is not None,
            },
            "scheduler": scheduler.snapshot(),
            "loop": loop.stats(),
            "pd": {
                "peer_id": pd_peer_id,
                "kv_connector": dict(getattr(getattr(scheduler, "executor", None),
                                             "kv_connector", None).stats)
                if getattr(getattr(scheduler, "executor", None), "kv_connector", None)
                else None,
                "host_timing": dict(pd_timing),
                "host_inflight_bytes": pd_host_state["inflight_bytes"],
                "shed_429": m.requests_shed_429,
            },
            "capabilities": {
                "streaming": True,
                "sampling": "on-device: temperature, top_k, top_p, per-request seed; "
                            "temperature=0 is exact argmax",
                # Read from the running objects, never hardcoded (F-001): a
                # router or harness that discovers configuration here must see
                # what is actually serving.
                "prefix_cache": bool(
                    getattr(scheduler, "prefix_cache", None) is not None
                    and getattr(scheduler.prefix_cache, "enabled", True)
                ),
                "prefix_cache_max_blocks": getattr(
                    getattr(scheduler, "prefix_cache", None), "max_cached_blocks", None
                ),
                "preemption": (
                    str(scheduler.config.preemption_policy)
                    if getattr(getattr(scheduler, "config", None), "enable_preemption", False)
                    else False
                ),
                "attention_backend": type(getattr(scheduler, "backend", None)).__name__,
                "tensor_parallel": getattr(getattr(scheduler, "executor", None), "tp", 1),
                "cuda_graphs": (
                    list(scheduler.executor.graph_runner.sizes)
                    if getattr(getattr(scheduler, "executor", None), "graph_runner", None)
                    else False
                ),
                "attention_backend_fallback": getattr(
                    getattr(scheduler, "backend", None), "fallback_reason", None
                ),
                "multimodal": _multimodal_capabilities(),
            },
        }
        return JSONResponse(status_code=200 if ok else 503, content=payload)

    @app.get("/metrics")
    async def metrics_endpoint():
        """
        JSON, read by the benchmark harness. `/metrics/prometheus` renders the
        same state for scrapers; this one stays the source the artifact pipeline
        uses, because a scrape format is lossy about units and source in exactly
        the way the artifact schema refuses to be.
        """
        alloc = getattr(scheduler, "allocator", None)
        registered: dict[str, Any] = {
            "output_tok_s": m.output_tokens_total / m.uptime_s,
        }
        registered.update(_process_memory())
        return {
            # Names below come from serving/metrics/artifact.py's REGISTRY and
            # mean exactly what it says they mean (R16). Their specs travel with
            # them so a reader never has to guess the source of a number.
            "registered": registered,
            "metric_specs": {
                name: {
                    "quantity": REGISTRY.get(name).quantity,
                    "unit": REGISTRY.get(name).unit,
                    "source": REGISTRY.get(name).source,
                }
                for name in sorted(registered)
            },
            "not_emitted": {
                "queue_wait_ms": (
                    "Registered as 'intended dispatch -> admission'. The server "
                    "cannot observe intended dispatch — only the load generator "
                    "knows it (R1) — so emitting arrival-to-admission under this "
                    "name would put two quantities behind one name (R16)."
                ),
            },
            "server": {
                "requests_received": m.requests_received,
                "requests_streaming": m.requests_streaming,
                "requests_completed": m.requests_completed,
                "requests_cancelled": m.requests_cancelled,
                "requests_shed_429": m.requests_shed_429,
                "requests_failed": m.requests_failed,
                "output_tokens_total": m.output_tokens_total,
                "prompt_tokens_total": m.prompt_tokens_total,
                "empty_detokenizations_total": m.empty_detokenizations_total,
                "uptime_s": m.uptime_s,
            },
            "scheduler": scheduler.snapshot(),
            **({"multimodal": _multimodal_section()}
               if _multimodal_section() is not None else {}),
            "allocator": {
                "num_blocks": alloc.num_blocks,
                "block_size": alloc.block_size,
                "watermark_blocks": alloc.watermark_blocks,
                "blocks_free": alloc.num_free,
                "blocks_used": alloc.num_used,
                "utilization": alloc.utilization,
                "total_allocated": alloc.total_allocated,
                "total_freed": alloc.total_freed,
                "peak_used": alloc.peak_used,
                "tokens_capacity": alloc.tokens_capacity(),
            } if alloc is not None else None,
            "loop": loop.stats(),
        }

    @app.get("/metrics/prometheus")
    async def metrics_prometheus():
        """
        The same state as `/metrics`, in Prometheus exposition format.

        ADDITIVE, not a replacement. The benchmark harness reads the JSON
        endpoint and the artifact schema is what backs a published number; this
        one is for scraping, dashboards, and alerts. Two renderings of one set of
        counters — there is no second source of truth.

        Content type is the text-format 0.0.4 media type; `version=0.0.4` is not
        decoration, it is how a scraper knows not to try to parse this as
        protobuf or OpenMetrics.
        """
        return Response(
            content=prom.render_server_metrics(
                m, scheduler, loop, guard=guard, process_memory=_process_memory()
            ),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app


def _process_memory() -> dict[str, float]:
    """`host_rss_mb` and `gpu_mem_mb` — two numbers, two names, on purpose (R16)."""
    out: dict[str, float] = {}
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes. Getting this wrong by 1024x is
        # the kind of thing that survives review because the number still looks
        # like a memory figure.
        import sys as _sys

        out["host_rss_mb"] = rss / (1024 * 1024) if _sys.platform == "darwin" else rss / 1024
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu_mem_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------------------
# Production wiring
# ---------------------------------------------------------------------------


def build_default_app(
    weights_path: str | None = None,
    device: str = "cuda:0",
    block_size: int = 16,
    watermark_blocks: int | None = None,
    max_batch_size: int = 32,
    max_prefill_tokens: int = 512,
    max_waiting: int = 1024,
    total_vram_bytes: int | None = None,
    prefer_flashinfer: bool = True,
    config: ServerConfig | None = None,
) -> FastAPI:
    """
    Wire the real engine + backend + allocator + scheduler, then hand them to
    `create_app`.

    Deliberately nothing but wiring, and deliberately NOT imported at module
    scope: `torch`, `transformers`, the engine, and the weights are all required
    here and none of them are required to test the HTTP surface. Every import in
    this function is local for that reason.

    Note what is NOT here: no global mutable model, no `@app.on_event("startup")`
    that populates module-level `_model` / `_tokenizer` (engine/server.py:15-31).
    Those globals are what make that server impossible to instantiate twice, and
    impossible to test at all without weights on disk.
    """
    # `uvicorn --factory` calls this with NO arguments, so every default here has
    # to be correct unattended. Weights are large and gated and therefore live
    # outside the repo; LLM_WEIGHTS_PATH is how the Slurm job points at them
    # without symlinking into vendor/ (which dirties the submodule and makes the
    # run unpublishable — see results/p1/RESULTS.md §3).
    if weights_path is None:
        weights_path = os.environ.get("LLM_WEIGHTS_PATH", "weights")
    # Which visible GPU this replica uses. P/D over CUDA IPC needs both replicas
    # to SEE both GPUs (an IPC handle names a device ordinal in the exporter's
    # numbering), so they are separated by this rather than CUDA_VISIBLE_DEVICES.
    device = os.environ.get("SERVING_DEVICE", device)

    # Baseline B2 is selected by environment because the server is launched by a
    # Slurm script, not by Python. Same process, same wiring, one flag.
    _static = os.environ.get("SERVING_STATIC_BATCHING") == "1"

    # Benchmark knobs, read from the environment because the server is launched
    # by a Slurm script rather than by Python. Each one selects a CONFIGURATION
    # of the same binary — no code path is special-cased for benchmarking, so an
    # arm of a comparison cannot accidentally be a different program.
    #
    #   SERVING_KV_BLOCKS    override the derived pool size. Phase 3 needs a
    #                        pool small enough that the allocator genuinely runs
    #                        out, and a control pool large enough that it never
    #                        does. Both must be the same server.
    #   SERVING_PREEMPTION   recompute | swap
    #   SERVING_PREFIX_CACHE 0 disables the radix cache (the Phase 4 control arm)
    #
    # Image serving (a checkpoint with a vision encoder, tp=1 only):
    #   SERVING_MAX_ENCODE_TILES_PER_STEP  cap on encoder tiles per step, 0 = none
    #   SERVING_IMAGE_CACHE_BYTES          image-cache budget, 0 = off (default 2 GiB)
    #   SERVING_IMAGE_CACHE_LAZY           1 = look the prefix cache up before encoding
    #   SERVING_MAX_IMAGES_PER_REQUEST     default 4
    #   SERVING_VISION                     0 = serve the checkpoint text-only
    #   SERVING_VISION_DTYPE               float16 (default) | float32
    #   SERVING_VISION_POSITION_IDS        arange (default) | hf_fp16 (FINDINGS V-011)
    #   SERVING_PREPROCESS_WORKERS         CPU preprocessing threads, default 4
    #   SERVING_MODEL_REVISION             goes into the image hash
    _kv_blocks_env = os.environ.get("SERVING_KV_BLOCKS")
    _preempt_env = os.environ.get("SERVING_PREEMPTION")
    _prefix_cache_on = os.environ.get("SERVING_PREFIX_CACHE", "1") != "0"

    import torch
    from transformers import AutoTokenizer

    from serving.backends.paged_torch import PagedTorchBackend
    from serving.memory.allocator import BlockAllocator
    from serving.memory.sizing import (
        DEFAULT_ACTIVATION_HEADROOM_BYTES,
        ModelKVShape,
        plan_kv_pool,
    )
    from serving.model.llama import LlamaServing
    from serving.model.loader import load_config, load_llama_weights
    from serving.scheduler.scheduler import Scheduler, SchedulerConfig

    # Serving-side loader (Phase 0.3): reads sharded checkpoints (8B ships as
    # four shards), which the engine loader cannot. At tp=1 LlamaServing is
    # bit-identical to the engine's LlamaModelGPU (tests/test_llama_serving.py).
    if str(device).startswith("cuda"):
        # Kernels that allocate on "the current device" (FlashInfer workspaces,
        # cuBLAS handles) must agree with the device the pool lives on.
        torch.cuda.set_device(torch.device(device))
    model_cfg = load_config(weights_path)
    # SERVING_TP>1 serves one model across that many GPUs (Phase 1A): the
    # scheduler is unchanged, the executor becomes a TP group whose ranks
    # 1..N-1 are spawned worker processes. See serving/executor/tp.py.
    tp = int(os.environ.get("SERVING_TP", "1"))
    executor = None
    if tp == 1:
        weights = load_llama_weights(weights_path, model_cfg, device=device)
        model = LlamaServing(weights, model_cfg, device=device)
        weight_bytes = sum(
            t.numel() * t.element_size()
            for t in {id(v): v for v in weights.values() if torch.is_tensor(v)}.values()
        )
    else:
        from serving.model.loader import expected_local_shapes
        from serving.parallel.context import ParallelContext

        model = None
        # Exact per-rank bytes from the shard shapes (embeddings and norms are
        # replicated, everything else is 1/tp), known before anything loads.
        weight_bytes = 2 * sum(
            math.prod(shape) for shape in
            expected_local_shapes(model_cfg, ParallelContext(rank=0, world_size=tp)).values()
        )
    # The id the OpenAI surface reports. Defaults to the 1B id every existing
    # benchmark expects; an 8B run sets SERVING_MODEL_ID so its artifacts name it.
    if config is None and os.environ.get("SERVING_MODEL_ID"):
        config = ServerConfig(model_id=os.environ["SERVING_MODEL_ID"])
    from serving.model.profile import profile_of

    profile = profile_of(model_cfg)
    tokenizer = HFChatTokenizer(AutoTokenizer.from_pretrained(weights_path), profile=profile)

    # -- image path: encoder weights, image processor, memory reservation ------
    vision = None
    image_processor = None
    image_cache_bytes = 0
    vision_headroom = 0
    tile_cap = int(os.environ.get("SERVING_MAX_ENCODE_TILES_PER_STEP", "0"))
    encode_ahead_tokens = 0
    if profile.is_multimodal and os.environ.get("SERVING_VISION", "1") != "0":
        if tp > 1:
            print("WARNING: image requests are not supported with SERVING_TP>1; "
                  "serving this checkpoint text-only", flush=True)
        else:
            try:
                from serving.memory.sizing import plan_vision_reservation
                from serving.model import siglip
                from serving.model.loader import load_vision_weights
                from serving.model.vision import VisionEncoder
                from serving.multimodal.preprocess import load_image_processor

                image_processor = load_image_processor(weights_path)
                v_dtype = getattr(torch, os.environ.get("SERVING_VISION_DTYPE", "float16"))
                pos_mode = os.environ.get("SERVING_VISION_POSITION_IDS", "arange")
                if pos_mode not in ("arange", "hf_fp16"):
                    raise ValueError(f"SERVING_VISION_POSITION_IDS={pos_mode!r}")
                vision = VisionEncoder(
                    load_vision_weights(weights_path, device=device, dtype=v_dtype,
                                        profile=profile),
                    out_dtype=torch.float16,
                    position_ids=(siglip.hf_position_ids(torch.float16)
                                  if pos_mode == "hf_fp16" else None),
                )
                from serving.multimodal.image_cache import DEFAULT_BUDGET_BYTES

                image_cache_bytes = int(os.environ.get(
                    "SERVING_IMAGE_CACHE_BYTES", str(DEFAULT_BUDGET_BYTES)))
                # Encoded images wait on the device between the encoder and
                # prefill. Bound that queue and reserve room for it, and for the
                # images of one full running batch (one 17-tile image each).
                row_bytes = int(model_cfg["hidden_size"]) * 2          # fp16 vectors
                ahead_bytes = int(os.environ.get(
                    "SERVING_ENCODE_AHEAD_BYTES", str(512 * 2**20)))
                encode_ahead_tokens = max(0, ahead_bytes // row_bytes)
                # The bound is checked before a request's encode starts, so one
                # step can overshoot it by the largest encoder call.
                running_bytes = (max_batch_size + 32) * 17 * vision.tokens_per_tile * row_bytes
                reservation = plan_vision_reservation(
                    vision.weight_bytes(), image_cache_bytes,
                    tiles_per_encoder_call=min(tile_cap, 32) if tile_cap > 0 else 32,
                    encoder_dtype_bytes=torch.empty((), dtype=v_dtype).element_size(),
                    request_vector_bytes=(ahead_bytes if encode_ahead_tokens else 0)
                    + running_bytes)
                vision_headroom = reservation.total_bytes
                print(f"vision: dtype={v_dtype} position_ids={pos_mode} "
                      f"{reservation.note()}", flush=True)
            except Exception as exc:  # noqa: BLE001 — text serving must survive this
                # A missing torchvision (FINDINGS V-004) or vlm extra must not
                # take the text path down with it, and must not be silent.
                if os.environ.get("SERVING_REQUIRE_VISION") == "1":
                    raise
                print(f"WARNING: image path disabled ({type(exc).__name__}: {exc}); "
                      "serving this checkpoint text-only", flush=True)
                vision = image_processor = None
                image_cache_bytes = vision_headroom = encode_ahead_tokens = 0

    n_layers = model_cfg["num_hidden_layers"]
    n_kv_heads = model_cfg["num_key_value_heads"] // tp      # per rank
    n_heads = model_cfg["num_attention_heads"] // tp
    head_dim = model_cfg["head_dim"]

    # Size the pool from the REAL device capacity when there is one. The nominal
    # constant in serving/memory/sizing.py is a planning figure; the driver
    # reports somewhat less, and sizing a pool from marketing capacity is how a
    # replica OOMs on its first full batch.
    if total_vram_bytes is None:
        total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    plan = plan_kv_pool(
        total_vram_bytes=total_vram_bytes,
        model_weight_bytes=weight_bytes,
        block_size=block_size,
        shape=ModelKVShape(
            name=model_cfg.get("_name_or_path", "model"),
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dtype_bytes=2,
        ),
        # CUDA graphs need memory the eager path does not: one graph pool (the
        # largest batch's activations and logits) plus a FlashInfer workspace
        # and static CSR buffers PER captured size. Job 17082709 sized the pool
        # without this and OOMed during capture on an H200 with 43 MiB free.
        activation_headroom_bytes=(
            DEFAULT_ACTIVATION_HEADROOM_BYTES
            # Encoder weights, encoder activations and the image cache's budget
            # all live on this device next to the KV pool (0 on a text server).
            + vision_headroom
            + (int(float(os.environ.get("SERVING_GRAPH_HEADROOM_GB", "4")) * 2**30)
               if os.environ.get("SERVING_CUDA_GRAPHS") == "1" else 0)
            # Extra activation room for replicas that run whole prompts at once:
            # a P/D prefill replica OOMed on full-prompt logits (~500 MiB each,
            # job 17123536) with the default headroom.
            + int(float(os.environ.get("SERVING_EXTRA_HEADROOM_GB", "0")) * 2**30)
            # Tensor parallelism needs device memory the caching allocator never
            # sees (NCCL communicator buffers, per-stream cuBLAS workspace). With
            # the default headroom an eager tp=2 replica on H200 ran with ~0 MiB
            # free and failed a layer-0 GEMM with CUBLAS_STATUS_EXECUTION_FAILED
            # at the same step every run (jobs 17106105–17132269); with 4 GB more
            # it served 11750 steps and free memory never moved (job 17139673).
            + (int(float(os.environ.get("SERVING_TP_HEADROOM_GB", "4")) * 2**30)
               if tp > 1 else 0)),
    )

    # ONE source of truth for the pool size. The env override exists so a
    # benchmark can force real allocator exhaustion (P3) or run several replicas
    # on one GPU (P5); without it every server sizes its pool from TOTAL VRAM and
    # the second one on a node OOMs before it can load weights.
    n_blocks = int(_kv_blocks_env) if _kv_blocks_env else plan.num_blocks

    backend = None
    fallback_reason: str | None = None
    if tp > 1:
        import atexit

        from serving.executor.tp import TPExecutor

        executor = TPExecutor(
            weights_path, tp, backend_kind="flashinfer" if prefer_flashinfer else "paged_torch",
            num_blocks=n_blocks, block_size=block_size,
        )
        atexit.register(executor.shutdown)
        model, backend = executor.model, executor.backend
        backend.fallback_reason = None
    elif prefer_flashinfer:
        try:
            from serving.backends.flashinfer_backend import FlashInferBackend

            backend = FlashInferBackend(
                num_layers=n_layers, num_blocks=n_blocks, block_size=block_size,
                n_kv_heads=n_kv_heads, n_heads=n_heads, head_dim=head_dim, device=device,
            )
        except Exception as exc:  # noqa: BLE001 — the fallback IS the design (R18)
            # ...but never a SILENT one (F-002). A broken FlashInfer install
            # used to produce plausible, much slower numbers from the reference
            # backend in an artifact that looked valid.
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: FlashInfer unavailable, falling back to PagedTorchBackend "
                  f"({fallback_reason})", flush=True)
            if os.environ.get("SERVING_REQUIRE_FLASHINFER") == "1":
                raise RuntimeError(
                    "SERVING_REQUIRE_FLASHINFER=1 and FlashInfer failed to load"
                ) from exc
            backend = None
    if backend is None:
        backend = PagedTorchBackend(
            num_layers=n_layers, num_blocks=n_blocks, block_size=block_size,
            n_kv_heads=n_kv_heads, n_heads=n_heads, head_dim=head_dim, device=device,
        )
        backend.fallback_reason = fallback_reason

    if watermark_blocks is None:
        # Enough headroom for every sequence in a full batch to take one more
        # block. That is the condition the watermark exists to guarantee
        # (docs/ARCHITECTURE.md §3.3): admission must stop BEFORE the running set
        # becomes unsteppable, not after.
        watermark_blocks = max_batch_size

    allocator = BlockAllocator(
        num_blocks=n_blocks, block_size=block_size, watermark_blocks=watermark_blocks
    )

    # The allocator hands out block IDS; the backend owns the TENSORS those ids
    # index. If the allocator's pool were ever the larger of the two it would
    # hand out an id with no storage behind it. Asserted rather than assumed.
    assert allocator.num_blocks == backend.num_blocks, (
        f"allocator has {allocator.num_blocks} blocks but the backend pool has "
        f"{backend.num_blocks}; block ids would index storage that does not exist"
    )
    from serving.cache.radix import RadixCache
    from serving.scheduler.preemption import PreemptionPolicy

    # `block_copy` is what makes copy-on-write real: the cache asks the BACKEND
    # to duplicate a block's KV, because the cache owns indices and the backend
    # owns tensors. Without it, COW would silently share a block it had promised
    # to copy.
    # Residency budget (F-006). Default None = evict on demand, which is
    # correct now that both admission AND decode growth reclaim cache before
    # anything else (F-004) — the same policy vLLM uses. A bound is still
    # available for experiments that want cache occupancy capped.
    _cache_max_env = os.environ.get("SERVING_PREFIX_CACHE_MAX_BLOCKS")
    prefix_cache = (
        RadixCache(
            allocator,
            block_copy=getattr(backend, "copy_block", None),
            max_cached_blocks=int(_cache_max_env) if _cache_max_env else None,
        )
        if _prefix_cache_on else None
    )
    # SERVING_MAX_PREFILL_TOKENS / SERVING_MAX_BATCH_SIZE override the arguments
    # (scripts/vlm/g3_gate.py sweeps the prefill chunk size through the former).
    max_prefill_tokens = int(os.environ.get("SERVING_MAX_PREFILL_TOKENS", max_prefill_tokens))
    sched_cfg = SchedulerConfig(
        max_batch_size=max_batch_size,
        max_prefill_tokens=max_prefill_tokens,
        max_waiting=max_waiting,
        static_batching=_static,
    )
    if _preempt_env:
        sched_cfg.preemption_policy = PreemptionPolicy(_preempt_env.lower())
    sched_cfg.queue_order = os.environ.get("SERVING_QUEUE_ORDER", "fcfs")
    # Stop ids from the model profile (Llama 3's for a Llama checkpoint).
    from serving.model.profile import stop_ids_of

    sched_cfg.stop_ids = stop_ids_of(model_cfg)
    sched_cfg.max_encode_tiles_per_step = tile_cap
    sched_cfg.max_encode_ahead_tokens = encode_ahead_tokens
    sched_cfg.lazy_image_encode = os.environ.get("SERVING_IMAGE_CACHE_LAZY", "0") == "1"
    image_cache = None
    if vision is not None:
        from serving.multimodal.image_cache import ImageCache

        image_cache = ImageCache(image_cache_bytes)
    # Phase 3 session retention: SERVING_RETENTION=drop|pin|offload|adaptive.
    # Unset means no manager at all (identical to every earlier phase).
    retention_cfg = None
    _ret = os.environ.get("SERVING_RETENTION")
    if _ret:
        from serving.scheduler.retention import Retention, RetentionConfig

        retention_cfg = RetentionConfig(
            policy=Retention(_ret.lower()),
            pin_ttl_s=float(os.environ.get("SERVING_PIN_TTL_S", "5")),
            max_pinned_fraction=float(os.environ.get("SERVING_PIN_MAX_FRACTION", "0.5")),
        )
    scheduler = Scheduler(model, backend, allocator, sched_cfg, prefix_cache=prefix_cache,
                          executor=executor, retention=retention_cfg, image_cache=image_cache)
    multimodal = None
    if vision is not None:
        from pathlib import Path as _Path

        from serving.server.multimodal import MultimodalConfig, MultimodalRuntime

        scheduler.executor.vision = vision
        multimodal = MultimodalRuntime(image_processor, MultimodalConfig(
            model_id=str(model_cfg.get("_name_or_path") or _Path(weights_path).name),
            revision=os.environ.get("SERVING_MODEL_REVISION",
                                    _Path(weights_path).resolve().name),
            max_images_per_request=int(os.environ.get("SERVING_MAX_IMAGES_PER_REQUEST", "4")),
            preprocess_workers=int(os.environ.get("SERVING_PREPROCESS_WORKERS", "4")),
            tokens_per_tile=vision.tokens_per_tile,
        ))
        print(f"multimodal: image_cache_bytes={image_cache_bytes} "
              f"max_encode_tiles_per_step={tile_cap} "
              f"max_encode_ahead_tokens={encode_ahead_tokens} "
              f"lazy={sched_cfg.lazy_image_encode} "
              f"max_images_per_request={multimodal.config.max_images_per_request}",
              flush=True)
    # Pinned host slab for offloaded / swapped KV (Phase 3). Allocated once
    # here, at startup, instead of a fresh pinned tensor per offload (whose
    # page-locking stalled the whole server; results/p3_agent). The scheduler's
    # swap budget is set to exactly the slab, so an offload that would not fit
    # is refused at reserve time and degrades to DROP, never fails mid-copy.
    _slab_gb = os.environ.get("SERVING_SWAP_SLAB_GB")
    if _slab_gb and executor is None:
        from serving.scheduler.preemption import KVSwapSpace

        _probe = KVSwapSpace(backend)
        slab_blocks = int(float(_slab_gb) * 2**30) // _probe.bytes_for(1)
        scheduler.executor._swap = KVSwapSpace(backend, slab_blocks=slab_blocks)
        scheduler.config.swap_space_bytes = slab_blocks * _probe.bytes_for(1)
        print(f"swap slab: {slab_blocks} blocks, "
              f"{scheduler.config.swap_space_bytes / 2**30:.1f} GiB pinned", flush=True)
    # CUDA-graph decode (Phase 0.5, results/p05_cuda_graph). Opt-in, and
    # FlashInfer only: the reference backend's attention is a Python loop.
    graph_sizes: list[int] | None = None
    if os.environ.get("SERVING_CUDA_GRAPHS") == "1" and executor is not None:
        # Tensor parallel: every rank captures its shard's decode graphs, the
        # all-reduces included (serving/executor/tp.py). Ranks run FlashInfer.
        from serving.executor.cuda_graph import DEFAULT_SIZES

        cfg_eff = config or ServerConfig()
        graph_sizes = sorted({s for s in DEFAULT_SIZES if s < max_batch_size}
                             | {max_batch_size})
        scratch = allocator.allocate(1)[0]
        executor.enable_cuda_graphs(
            scratch_block=scratch, page_size=block_size,
            max_pages_per_seq=-(-(cfg_eff.max_prompt_tokens + cfg_eff.max_tokens_cap)
                                // block_size),
            sizes=graph_sizes)
    elif os.environ.get("SERVING_CUDA_GRAPHS") == "1" and executor is None:
        from serving.backends.flashinfer_backend import FlashInferBackend as _FIB
        from serving.executor.cuda_graph import DEFAULT_SIZES, DecodeGraphRunner

        if isinstance(backend, _FIB):
            cfg_eff = config or ServerConfig()
            graph_sizes = sorted({s for s in DEFAULT_SIZES if s < max_batch_size}
                                 | {max_batch_size})
            # One block, reserved forever: where padding rows write their KV.
            scratch = allocator.allocate(1)[0]
            runner = DecodeGraphRunner(
                model, backend, scratch_block=scratch, page_size=block_size,
                max_pages_per_seq=-(-(cfg_eff.max_prompt_tokens + cfg_eff.max_tokens_cap)
                                    // block_size),
                sizes=graph_sizes,
            )
            runner.capture()
            scheduler.executor.graph_runner = runner
        else:
            print("WARNING: SERVING_CUDA_GRAPHS=1 ignored: needs the FlashInfer backend",
                  flush=True)
    if executor is not None and prefix_cache is not None:
        # Under TP a copy-on-write must happen on EVERY rank's shard, so it
        # becomes a planned op rather than a direct call on rank 0's backend.
        from serving.scheduler.output import CopyBlock

        prefix_cache._block_copy = lambda src, dst: scheduler._pending_ops.append(
            CopyBlock(src, dst))
    print(
        f"config: kv_blocks={allocator.num_blocks} "
        f"preemption={sched_cfg.preemption_policy} "
        f"prefix_cache={'on' if prefix_cache else 'OFF'} "
        f"prefix_cache_max_blocks={_cache_max_env or 'none'} "
        f"attention_backend={type(backend).__name__} "
        f"tp={tp} "
        f"cuda_graphs={graph_sizes or 'off'} "
        f"static_batching={_static}",
        flush=True,
    )
    if _static:
        # Loud, because a baseline silently measured as the system under test is
        # the worst possible benchmark error: both configurations would report
        # the same number and the comparison would look like a null result.
        print(
            "SERVING_STATIC_BATCHING=1 — running BASELINE B2 (static batching), "
            "not the system under test.",
            flush=True,
        )
    app = create_app(scheduler, tokenizer, config=config, multimodal=multimodal)
    if os.environ.get("SERVING_GC_FREEZE", "1") == "1":
        # Move everything alive after model load (weights' Python wrappers,
        # tokenizer tables, the radix tree root, ...) into the permanent
        # generation, so a full collection no longer walks it. The slow-step
        # trace showed 205-240 ms GC pauses inside single decode steps (Phase 3
        # trace runs; P/D decode replica, job 17138567).
        import gc

        gc.collect()
        gc.freeze()
    return app
