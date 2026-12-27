"""
The encode stage: what happens to a request's images before it may prefill.

WHERE THIS SITS
---------------
A text request goes `WAITING -> PREFILL -> DECODE`. A request with images gets
one more state in front, `ENCODING`: it waits there until every image it needs
has been turned into vectors, then joins the ordinary waiting queue. Nothing
after that point knows the request ever had an image, except batch assembly,
which splices the vectors in (`serving/engine_iface/batch.py`).

This module is the scheduler's bookkeeping for that state. It runs on the
scheduler's thread only and touches no GPU: encoder work is PLANNED here as
`EncodeImages` ops and carried out by the executor before the forward pass of
the same step, so the encoder and the language model take turns on the GPU.

THREE WAYS AN IMAGE BECOMES "READY"
-----------------------------------
For each image a request carries, exactly one of these happens:

  hit        The image cache (`serving/multimodal/image_cache.py`) already holds
             its vectors. The request pins them until it retires.
  encode     Nobody has it. The request OWNS an encode job; the job's tiles are
             planned over one or more steps (see the tile budget below).
  coalesce   Another request already owns an encode of the same image. This
             request waits for that job and does no work of its own.

and, only in lazy mode (`SchedulerConfig.lazy_image_encode`):

  lazy skip  The prefix cache already holds KV for a prompt prefix that covers
             every position of the image, so the language model will never look
             at those embeddings. The encoder is skipped. If that KV has been
             evicted by the time the request is admitted (or after a recompute
             preemption), admission sends the request back here and the image is
             encoded after all (`requeue`).

THE TILE BUDGET
---------------
`SchedulerConfig.max_encode_tiles_per_step` caps the tiles ONE step may encode
(0 means no cap). It is the encoder's version of chunked prefill: a 17-tile
image under a cap of 4 spreads over five steps, and decoding requests get a
forward pass between each slice. Jobs are served first come, first served.

WHO OWNS WHAT
-------------
  * A job holds the pixels. If its owner is cancelled while other requests are
    waiting on the same image, the image cache hands the encode to the oldest
    waiter and the job simply continues under the new owner, keeping the tiles
    already encoded.
  * A request holds a reference to each ready image's vectors until it retires
    (`RequestImage.vectors`). With the cache on that is the cache's own tensor,
    which the request also pins, so eviction cannot take it. With the cache off
    or the insert refused it is the request's own tensor. Either way recompute
    preemption can always splice the same vectors again.

PIXELS MAY ARRIVE LATE
----------------------
The server skips CPU preprocessing when it expects a hit (`needs_pixels`). That
expectation can turn out wrong: the entry is evicted first, or the owner of an
in-flight encode is cancelled and this request inherits the job. The stage then
calls `Request.on_need_pixels(request, image)`; the server preprocesses in its
thread pool and answers with `Scheduler.provide_pixels`. Until then the request
simply stays in ENCODING, and `actionable()` is False so the scheduler loop does
not spin while it waits.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import torch

from serving.multimodal.image_cache import ImageCache, LookupStatus
from serving.scheduler.output import EncodeImages, StepResult

if TYPE_CHECKING:
    from serving.scheduler.scheduler import Request, Scheduler

__all__ = ["EncodeStage", "ImageStatus", "ImageTimings", "RequestImage"]

_INDEX_BITS = 11
_INDEX_MASK = (1 << _INDEX_BITS) - 1


class ImageStatus(StrEnum):
    NEW = "new"            # not looked up yet
    LAZY = "lazy"          # encoder skipped: cached KV covers its positions
    WAITING = "waiting"    # another request owns the encode
    OWNER = "owner"        # this request owns an encode job
    READY = "ready"        # vectors in hand


@dataclass(eq=False)
class RequestImage:
    """One distinct image of one request."""

    key: int
    """The image hash (`serving/multimodal/hashing.image_hash`): cache key and
    the upper bits of this image's virtual ids."""
    n_tiles: int
    pixel_values: Any = None
    """`(n_tiles, 3, tile, tile)` float32 on the CPU, or None when preprocessing
    was skipped (see `EncodeStage.needs_pixels`)."""
    vectors: Any = None
    """`(n_tiles * tokens_per_tile, hidden)` once ready. May be given up front."""
    tokens_per_tile: int = 81
    status: ImageStatus = ImageStatus.NEW
    last_pos: int = -1
    """Last prompt position holding one of this image's virtual ids."""
    lookup: str | None = None
    """How the image was resolved: "hit", "miss", "coalesced" or "lazy"."""

    @property
    def n_tokens(self) -> int:
        return self.n_tiles * self.tokens_per_tile


@dataclass
class ImageTimings:
    """Per-request image statistics, reported in the response's `mm` object."""

    enqueued_at: float = 0.0
    started_at: float = 0.0
    """When the first tile of a job this request owns was planned."""
    ready_at: float = 0.0
    encode_s: float = 0.0
    """Measured encoder time of the jobs this request owned."""
    preprocess_s: float = 0.0
    """CPU preprocessing time; filled in by the server, which runs that stage."""
    hits: int = 0
    misses: int = 0
    coalesced: int = 0
    lazy_skips: int = 0
    tiles_encoded: int = 0

    @property
    def encode_wait_s(self) -> float:
        """Entering the encode queue to the first planned tile (or to ready, for
        a request that never encoded anything itself)."""
        if not self.enqueued_at:
            return 0.0
        end = self.started_at or self.ready_at
        return max(0.0, end - self.enqueued_at) if end else 0.0


@dataclass(eq=False)
class _Job:
    job_id: int
    key: int
    owner: Request
    n_tiles: int
    tokens_per_tile: int
    shared: bool
    """True when the image cache tracks this encode as in flight (cache on)."""
    pixels: Any = None
    next_tile: int = 0          # tiles planned so far
    done_tiles: int = 0         # tiles whose vectors came back
    chunks: list = field(default_factory=list)
    seconds: float = 0.0


class EncodeStage:
    def __init__(self, scheduler: Scheduler):
        self.sched = scheduler
        self.jobs: list[_Job] = []
        self._jobs_by_id: dict[int, _Job] = {}
        self._job_ids = itertools.count()
        self._by_id: dict[str, Request] = {}
        self.stats = {
            "image_requests": 0,
            "images": 0,
            "tiles_encoded": 0,
            "encode_ops": 0,
            "encode_seconds": 0.0,
            "lazy_skips": 0,
            "lazy_requeues": 0,
            "pixel_requests": 0,
            "ahead_deferrals": 0,
        }
        self._ahead_tokens = 0

    # ------------------------------------------------------------------ queries

    @property
    def cache(self) -> ImageCache:
        return self.sched.image_cache

    @property
    def seen(self) -> bool:
        """Has this server handled any image request (or is it set up to)?"""
        return bool(self.stats["image_requests"]) or self.cache.enabled

    def actionable(self) -> bool:
        """
        Is there anything a step could do for the ENCODING requests right now?
        False while they all wait on CPU preprocessing, which keeps the
        scheduler loop from spinning (and from competing with the thread pool
        for the interpreter lock) during that wait.
        """
        if any(r.is_terminal() for r in self.sched.encoding):
            return True
        return any(j.pixels is not None and j.next_tile < j.n_tiles for j in self.jobs)

    def needs_pixels(self, key: int, prompt_ids: list[int] | None = None) -> bool:
        """
        Advisory, for the server: would a request carrying image `key` have to
        encode it? False when the vectors are resident or an encode is already
        under way, and in lazy mode when cached KV covers the image. A wrong
        "no" is repaired later through `Request.on_need_pixels`.
        """
        cache = self.cache
        if key in cache or cache.is_in_flight(key):
            return False
        if self.sched.config.lazy_image_encode and prompt_ids is not None:
            last = _last_positions(prompt_ids).get(key, -1)
            if 0 <= last < self._prefix_tokens(prompt_ids):
                return False
        return True

    def covered(self, req: Request) -> bool:
        """
        May this request prefill from `req.prefill_pos`? True unless an image
        without vectors (a lazy skip) has positions at or past it.
        """
        return all(im.vectors is not None or im.last_pos < req.prefill_pos
                   for im in req.images)

    # ------------------------------------------------------------------ arrival

    def validate(self, req: Request) -> None:
        """Index the request's image positions; raise on a malformed request."""
        keys = {im.key: im for im in req.images}
        if len(keys) != len(req.images):
            raise ValueError("Request.images must hold each distinct image once")
        last = _last_positions(req.prompt_ids, with_index=True)
        for h, (pos, max_index) in last.items():
            im = keys.get(h)
            if im is None:
                raise ValueError(
                    f"prompt holds virtual ids of image {h:032x}, which is not in "
                    "Request.images")
            if max_index >= im.n_tokens:
                raise ValueError(
                    f"prompt asks for vector {max_index} of image {h:032x}, which "
                    f"has {im.n_tokens}")
            im.last_pos = pos
        for im in req.images:
            if im.key not in last:
                im.last_pos = -1
            if im.vectors is not None:
                im.status = ImageStatus.READY

    def enter(self, req: Request, *, allow_lazy: bool = True) -> None:
        """
        Put a request into the encode stage: look every unresolved image up, and
        either park the request in `encoding` or pass it straight on to the
        waiting queue when there is nothing to wait for.
        """
        from serving.scheduler.scheduler import RequestState

        mm = req.mm
        if not mm.enqueued_at:
            mm.enqueued_at = time.perf_counter()
            self.stats["image_requests"] += 1
            self.stats["images"] += len(req.images)
        self._by_id[req.request_id] = req
        req.state = RequestState.ENCODING

        prefix_tokens = -1
        need: list[tuple[Request, RequestImage]] = []
        for im in req.images:
            if im.status in (ImageStatus.READY, ImageStatus.OWNER, ImageStatus.WAITING):
                continue
            if im.status is ImageStatus.LAZY:
                continue                    # still covered by cached KV
            if allow_lazy and self.sched.config.lazy_image_encode and im.key not in self.cache:
                if prefix_tokens < 0:
                    prefix_tokens = self._prefix_tokens(req.prefill_ids)
                if 0 <= im.last_pos < prefix_tokens:
                    im.status, im.lookup = ImageStatus.LAZY, "lazy"
                    mm.lazy_skips += 1
                    self.stats["lazy_skips"] += 1
                    continue
            self._acquire(req, im, need)

        if self._resolved(req):
            self._promote(req)
        elif req not in self.sched.encoding:
            self.sched.encoding.append(req)
        self._ask_for_pixels(need)

    def requeue(self, req: Request, covered_tokens: int) -> None:
        """
        Admission found a lazily skipped image whose KV is gone (only the first
        `covered_tokens` positions were still cached): encode it after all.
        """
        self.stats["lazy_requeues"] += 1
        for im in req.images:
            if im.status is ImageStatus.LAZY and im.last_pos >= covered_tokens:
                im.status = ImageStatus.NEW
        self.enter(req, allow_lazy=False)

    def _prefix_tokens(self, ids: list[int]) -> int:
        cache = self.sched.prefix_cache
        if cache is None or not cache.enabled:
            return 0
        return cache.match(ids).n_tokens

    def _acquire(self, req: Request, im: RequestImage, need: list) -> None:
        mm = req.mm
        look = self.cache.acquire(im.key, req.request_id)
        if look.status is LookupStatus.HIT:
            im.vectors, im.status, im.lookup = look.vectors, ImageStatus.READY, "hit"
            im.pixel_values = None
            mm.hits += 1
        elif look.status is LookupStatus.IN_FLIGHT:
            im.status, im.lookup = ImageStatus.WAITING, "coalesced"
            mm.coalesced += 1
        else:
            im.status, im.lookup = ImageStatus.OWNER, "miss"
            mm.misses += 1
            job = _Job(next(self._job_ids), im.key, req, im.n_tiles, im.tokens_per_tile,
                       shared=self.cache.enabled, pixels=im.pixel_values)
            self.jobs.append(job)
            self._jobs_by_id[job.job_id] = job
            if job.pixels is None:
                need.append((req, im))

    def _ask_for_pixels(self, need: list[tuple[Request, RequestImage]]) -> None:
        # Called last, with the stage's own state settled, because the callback
        # may answer synchronously through `provide_pixels`.
        for req, im in need:
            self.stats["pixel_requests"] += 1
            if req.on_need_pixels is None:
                self.fail(req, f"image {im.key:032x} must be encoded but the request "
                               "carries no pixels and no way to ask for them")
            else:
                req.on_need_pixels(req, im)

    def provide_pixels(self, request_id: str, key: int, pixel_values: Any) -> bool:
        """Late pixels for image `key` of a request in ENCODING. False if the
        request is gone or no longer needs them."""
        req = self._by_id.get(request_id)
        if req is None or req.is_terminal():
            return False
        im = next((i for i in req.images if i.key == key), None)
        if im is None or im.status is not ImageStatus.OWNER:
            return False
        if int(pixel_values.shape[0]) != im.n_tiles:
            self.fail(req, f"image {key:032x}: got {int(pixel_values.shape[0])} tiles, "
                           f"the prompt was built for {im.n_tiles}")
            return False
        im.pixel_values = pixel_values
        for job in self.jobs:
            if job.key == key and job.owner is req and job.pixels is None:
                job.pixels = pixel_values
        return True

    def fail(self, req: Request, message: str) -> None:
        """Mark a request failed; the next step retires it through the usual path."""
        from serving.scheduler.scheduler import RequestState

        if not req.is_terminal():
            req.state = RequestState.FAILED
            req.error = message

    # --------------------------------------------------------------- per step

    def before_admit(self) -> int:
        """Retire terminal ENCODING requests and plan this step's encoder work.
        Returns the number of tiles planned."""
        for req in [r for r in self.sched.encoding if r.is_terminal()]:
            self.sched._retire(req)

        cap = self.sched.config.max_encode_tiles_per_step
        budget = cap if cap > 0 else 1 << 30
        bound = self.sched.config.max_encode_ahead_tokens
        ahead = self.ahead_tokens() if bound > 0 and self.jobs else 0
        self._ahead_tokens = ahead
        deferred = False
        planned = 0
        now = 0.0
        for job in self.jobs:
            if budget <= 0:
                break
            if job.pixels is None or job.next_tile >= job.n_tiles:
                continue
            if bound > 0 and ahead >= bound and not self._started(job):
                # Backpressure: enough encoded images are already waiting for
                # prefill. Starting another request's encode would only move
                # the queue from host memory onto the device.
                deferred = True
                continue
            if bound > 0 and not self._started(job):
                ahead += job.n_tiles * job.tokens_per_tile
            n = min(job.n_tiles - job.next_tile, budget)
            a = job.next_tile
            self.sched._pending_ops.append(
                EncodeImages(job.job_id, job.key, job.pixels[a:a + n], first_tile=a))
            job.next_tile += n
            budget -= n
            planned += n
            mm = job.owner.mm
            if not mm.started_at:
                now = now or time.perf_counter()
                mm.started_at = now
        if deferred:
            self.stats["ahead_deferrals"] += 1
        return planned

    @staticmethod
    def _started(job: _Job) -> bool:
        """Has the encoder already done work for this job's request? Such a job
        is never held back: finishing it is what frees its vectors."""
        return job.next_tile > 0 or any(im.vectors is not None for im in job.owner.images)

    def ahead_tokens(self) -> int:
        """
        Image tokens (rows of encoded vectors) held on the device for requests
        whose prefill has not run: queued requests that are fully encoded,
        requests in ENCODING with some images ready, and tiles planned for jobs
        in progress. An image shared by several such requests counts once.
        """
        seen: set[int] = set()
        total = 0
        for req in (*self.sched.waiting, *self.sched.encoding):
            for im in getattr(req, "images", None) or ():
                if im.vectors is not None and im.key not in seen:
                    seen.add(im.key)
                    total += im.n_tokens
        for job in self.jobs:
            if job.key not in seen:
                total += job.next_tile * job.tokens_per_tile
        return total

    def on_encoded(self, result: StepResult) -> None:
        """Fold the executor's encoder output into the jobs; finish complete ones."""
        for job_id, vectors in result.encoded.items():
            job = self._jobs_by_id.get(job_id)
            if job is None:
                continue                    # job dropped: its owner retired
            secs = result.encode_seconds.get(job_id, 0.0)
            n = int(vectors.shape[0]) // job.tokens_per_tile
            job.chunks.append(vectors)
            job.done_tiles += n
            job.seconds += secs
            self.stats["tiles_encoded"] += n
            self.stats["encode_ops"] += 1
            self.stats["encode_seconds"] += secs
            job.owner.mm.tiles_encoded += n
            job.owner.mm.encode_s += secs
            if job.done_tiles >= job.n_tiles:
                self._finish(job)

    def _finish(self, job: _Job) -> None:
        vectors = job.chunks[0] if len(job.chunks) == 1 else torch.cat(job.chunks)
        self._drop_job(job)
        cache = self.cache
        if job.shared and cache.enabled:
            if vectors.dtype != cache.dtype:
                vectors = vectors.to(cache.dtype)
            done = cache.complete(job.key, vectors)
            vectors, attached = done.vectors, done.waiters
        else:
            attached = (job.owner.request_id,)
        for request_id in attached:
            req = self._by_id.get(request_id)
            if req is None or req.is_terminal():
                continue
            for im in req.images:
                if im.key == job.key and im.vectors is None:
                    im.vectors, im.status = vectors, ImageStatus.READY
                    im.pixel_values = None
            if req in self.sched.encoding and self._resolved(req):
                self._promote(req)

    def _drop_job(self, job: _Job) -> None:
        if job in self.jobs:
            self.jobs.remove(job)
        self._jobs_by_id.pop(job.job_id, None)
        job.pixels = None

    @staticmethod
    def _resolved(req: Request) -> bool:
        return all(im.status in (ImageStatus.READY, ImageStatus.LAZY) for im in req.images)

    def _promote(self, req: Request) -> None:
        """ENCODING -> WAITING: every image is ready (or lazily skipped)."""
        from serving.scheduler.scheduler import RequestState

        sched = self.sched
        if req in sched.encoding:
            sched.encoding.remove(req)
        req.image_vectors = {im.key: im.vectors for im in req.images if im.vectors is not None}
        req.mm.ready_at = time.perf_counter()
        req.state = RequestState.WAITING
        if req.preemption_count:
            # It was a preempted victim at the front of the queue before it had
            # to come back here; it returns to the front.
            sched.waiting.insert(0, req)
        else:
            sched.waiting.append(req)

    # ----------------------------------------------------------------- retire

    def on_retire(self, req: Request) -> None:
        """
        Drop everything the request holds here: its pins, its place in any
        in-flight encode, and its tensors. Idempotent. An encode it owned passes
        to the oldest request waiting on the same image, tiles done so far
        included; with nobody waiting the job is dropped.
        """
        self._by_id.pop(req.request_id, None)
        if req in self.sched.encoding:
            self.sched.encoding.remove(req)
        handoffs = {h.key: h.new_owner for h in self.cache.release(req.request_id)}

        need: list[tuple[Request, RequestImage]] = []
        for job in [j for j in self.jobs if j.owner is req]:
            heir = self._by_id.get(handoffs.get(job.key, "")) if job.shared else None
            if heir is None:
                self._drop_job(job)
                continue
            job.owner = heir
            im = next(i for i in heir.images if i.key == job.key)
            im.status = ImageStatus.OWNER
            if job.pixels is None:
                job.pixels = im.pixel_values
                if job.pixels is None:
                    need.append((heir, im))
        for im in req.images:
            im.vectors = None
            im.pixel_values = None
        req.image_vectors = None
        self._ask_for_pixels(need)

    # ---------------------------------------------------------------- metrics

    def snapshot(self) -> dict[str, Any]:
        s = self.stats
        return {
            "encoding": len(self.sched.encoding),
            "encode_jobs": len(self.jobs),
            "image_requests_total": s["image_requests"],
            "images_total": s["images"],
            "tiles_encoded_total": s["tiles_encoded"],
            "encode_ops_total": s["encode_ops"],
            "encode_seconds_total": round(s["encode_seconds"], 6),
            "lazy_skips_total": s["lazy_skips"],
            "lazy_requeues_total": s["lazy_requeues"],
            "late_pixel_requests_total": s["pixel_requests"],
            "max_encode_tiles_per_step": self.sched.config.max_encode_tiles_per_step,
            "max_encode_ahead_tokens": self.sched.config.max_encode_ahead_tokens,
            "encode_ahead_tokens": self._ahead_tokens,
            "encode_ahead_deferrals_total": s["ahead_deferrals"],
            "lazy_image_encode": self.sched.config.lazy_image_encode,
        }


def _last_positions(ids: list[int], with_index: bool = False) -> dict:
    """image hash -> last prompt position holding one of its virtual ids
    (and, with `with_index`, the largest vector index asked for)."""
    out: dict[int, Any] = {}
    for pos, t in enumerate(ids):
        if t < 0:
            value = -t - 1
            h = value >> _INDEX_BITS
            if with_index:
                idx = value & _INDEX_MASK
                prev = out.get(h)
                out[h] = (pos, idx if prev is None else max(idx, prev[1]))
            else:
                out[h] = pos
    return out
