"""
Encoded-image cache: a byte-budgeted, pinned, least-recently-used store of the
projected vectors an image becomes (docs/private/VLM_SERVING_PLAN.md section 3.5).

WHAT THIS IS
------------
A map from an image's 128-bit content hash (a plain `int`, computed by
`serving/multimodal/hashing.py`) to the tensor the vision encoder and connector
produced for it: shape `[n_image_tokens, hidden]`, fp16, on whatever device the
caller handed it over on. A hit lets a request skip decoding, preprocessing and
the encoder entirely.

THE KEY IS THE WHOLE IDENTITY. THIS MODULE NEVER LOOKS INSIDE IT.
-----------------------------------------------------------------
Two requests share an entry exactly when their keys are equal integers. The
hash already covers the model revision and the processor fingerprint, so "same
bytes, different `longest_edge`" arrives here as two different ints and gets two
entries. This module adds no second notion of sameness (no shape match, no
"close enough"), because a cache that returned image 1's vectors for image 2
would be faster and wrong: output stays fluent and no metric moves.

PINS AND RECENCY ARE DIFFERENT QUESTIONS (same split as `serving/cache/radix.py`)
---------------------------------------------------------------------------------
Recency answers "which entry is least valuable to keep?". A pin answers "which
entry is legal to drop?". A live request pins every image it uses until it
retires, so recompute preemption can always splice the vectors in again. An
entry with at least one pin is never evicted, however old it is.

  * A pin is the pair (request id, key). It is a set member, not a counter, so
    the same request pinning the same image twice (one picture used twice in a
    prompt) holds ONE pin, and one `unpin` or `release` drops it.
  * `unpin` of a pin that does not exist is a no-op that returns False. Double
    unpin can therefore never drive a count negative or unpin somebody else.
  * Recency is stamped on insert and on a lookup hit only. Unpinning does not
    refresh it: retirement is the opposite of interest, and a long request must
    not make its image look popular just by finishing late.

ONE ENCODE PER IMAGE: THE IN-FLIGHT STATE
-----------------------------------------
`acquire` has three outcomes:

  HIT        vectors are returned and pinned for the request.
  MISS       nobody has this image. The key is now IN FLIGHT and the calling
             request OWNS the encode. It must later call `complete` (or `fail`).
  IN_FLIGHT  another request already owns the encode. The caller is attached as
             a waiter and must NOT encode. When the owner calls `complete`, the
             returned `Completion.waiters` names every attached request, and
             all of them (owner included) are already pinned.

"Waiting" is bookkeeping, not blocking. The scheduler loop is single-threaded,
so a waiter simply stays in its ENCODING state until the step in which the
owner's `complete` reports it.

If the owner retires before finishing (cancelled, errored), `release` hands the
encode to the oldest waiter and reports that as a `Handoff`, so the scheduler can
queue the encode for the new owner. With no waiters the in-flight record is
dropped. `fail(key)` drops the record outright and returns everyone attached so
the caller can retry or error them.

WHEN AN INSERT IS REFUSED
-------------------------
`complete` refuses to store, and changes nothing else, in two cases:

  * the entry alone is larger than the whole budget;
  * the entry does not fit in `budget - bytes held by pinned entries`, so no
    amount of legal eviction would make room.

Refusal is checked BEFORE any eviction, so a doomed insert never throws away
useful entries. `Completion.stored` is False, `Completion.vectors` is the
caller's own tensor, and the caller keeps it alive for the owner and the
waiters itself (for example on the request object). Those requests hold no pin
in that case, because there is no entry to pin.

DISABLED MODE
-------------
`budget_bytes=0` disables the cache. Every `acquire` is a MISS, nothing is ever
in flight, `complete` never stores and never reports waiters, and no tensor is
retained. This is the "all caches off" arm of the isolation tests: each request
encodes its own images.

THE BUDGET COUNTS TENSOR PAYLOAD BYTES
--------------------------------------
An entry costs `numel * element_size` (4.3 MB for a 4:3 image at 1,053 x 2,048
fp16). Python object overhead and allocator rounding are not counted. The stored
tensor is the caller's tensor, detached, NOT copied: the caller hands over
ownership and nobody may write to it afterwards. A view of a larger tensor would
keep the larger storage alive and break the accounting, so pass a tensor that
owns its storage.

THREAD SAFETY
-------------
NOT thread-safe. There is no lock. Every method, including `stats`, must be
called from one thread: the scheduler loop. Calling `acquire` or `complete`
from the preprocessing thread pool or from the HTTP event loop is a bug.

What IS safe from another thread: READING a tensor this cache returned. The
cache never mutates or frees a stored tensor in place. Eviction only drops the
cache's reference, so a tensor some other thread still holds stays valid. For
the same reason a `ImageCacheStats` snapshot, once returned, can be handed to
the metrics endpoint freely: it is an immutable copy.
"""

from __future__ import annotations

import enum
from collections import OrderedDict
from dataclasses import asdict, dataclass

import torch

__all__ = [
    "DEFAULT_BUDGET_BYTES",
    "Completion",
    "Handoff",
    "ImageCache",
    "ImageCacheStats",
    "Lookup",
    "LookupStatus",
]

DEFAULT_BUDGET_BYTES = 2 * 1024**3
"""2 GiB: about 460 photos at 4.3 to 5.6 MB each (plan section 3.5)."""


class LookupStatus(enum.Enum):
    HIT = "hit"
    MISS = "miss"
    IN_FLIGHT = "in_flight"


@dataclass(frozen=True)
class Lookup:
    """Result of `ImageCache.acquire`."""

    status: LookupStatus
    vectors: torch.Tensor | None = None
    """The cached tensor on a HIT, otherwise None."""
    owner: str | None = None
    """On IN_FLIGHT, the request that owns the encode (may be the caller itself
    when one prompt uses the same image twice)."""

    @property
    def hit(self) -> bool:
        return self.status is LookupStatus.HIT

    @property
    def must_encode(self) -> bool:
        """True when the caller is responsible for encoding and calling `complete`."""
        return self.status is LookupStatus.MISS


@dataclass(frozen=True)
class Completion:
    """Result of `ImageCache.complete`."""

    stored: bool
    """False when the insert was refused or the cache is disabled."""
    vectors: torch.Tensor
    """The tensor every attached request must use. Normally the argument itself;
    the already-resident tensor if the key was stored before this call."""
    waiters: tuple[str, ...]
    """Every request attached to the in-flight encode, owner first. Pinned when
    `stored` is True."""
    reason: str | None = None
    """Why the insert was refused: "disabled", "too_large" or "pinned_full"."""


@dataclass(frozen=True)
class Handoff:
    """An in-flight encode whose owner retired; `new_owner` must now encode `key`."""

    key: int
    new_owner: str


@dataclass(frozen=True)
class ImageCacheStats:
    """Immutable snapshot. The first block is monotonic counters, the second gauges."""

    hits: int
    misses: int
    coalesced: int
    """Lookups that attached to an encode already in flight (an encode avoided)."""
    inserts: int
    evictions: int
    evicted_bytes: int
    rejected_too_large: int
    rejected_pinned_full: int

    budget_bytes: int
    bytes_used: int
    bytes_pinned: int
    entries: int
    pinned_entries: int
    in_flight: int

    COUNTERS = (
        "hits",
        "misses",
        "coalesced",
        "inserts",
        "evictions",
        "evicted_bytes",
        "rejected_too_large",
        "rejected_pinned_full",
    )
    GAUGES = (
        "budget_bytes",
        "bytes_used",
        "bytes_pinned",
        "entries",
        "pinned_entries",
        "in_flight",
    )

    @property
    def lookups(self) -> int:
        return self.hits + self.misses + self.coalesced

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class _Entry:
    vectors: torch.Tensor
    nbytes: int
    pins: set[str]


@dataclass
class _InFlight:
    owner: str
    waiters: list[str]  # arrival order, unique, never contains the owner


def _nbytes(vectors: torch.Tensor) -> int:
    return vectors.numel() * vectors.element_size()


class ImageCache:
    """See the module docstring. Single-threaded: call only from the scheduler loop."""

    def __init__(
        self,
        budget_bytes: int = DEFAULT_BUDGET_BYTES,
        *,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        if budget_bytes < 0:
            raise ValueError(f"budget_bytes must be >= 0, got {budget_bytes}")
        self.budget_bytes = int(budget_bytes)
        self.dtype = dtype
        # Oldest first. `move_to_end` on insert and on a hit.
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._inflight: dict[int, _InFlight] = {}
        # request id -> keys it pins. Mirror of `_Entry.pins`, for O(pins) release.
        self._pins_by_request: dict[str, set[int]] = {}
        self._bytes_used = 0
        self._bytes_pinned = 0
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._inserts = 0
        self._evictions = 0
        self._evicted_bytes = 0
        self._rejected_too_large = 0
        self._rejected_pinned_full = 0

    # ------------------------------------------------------------------ queries

    @property
    def enabled(self) -> bool:
        return self.budget_bytes > 0

    @property
    def bytes_used(self) -> int:
        return self._bytes_used

    @property
    def bytes_pinned(self) -> int:
        return self._bytes_pinned

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def is_in_flight(self, key: int) -> bool:
        return key in self._inflight

    def is_pinned(self, key: int) -> bool:
        entry = self._entries.get(key)
        return entry is not None and bool(entry.pins)

    def pinned_by(self, key: int) -> frozenset[str]:
        entry = self._entries.get(key)
        return frozenset(entry.pins) if entry is not None else frozenset()

    def keys(self) -> list[int]:
        """Resident keys, least recently used first."""
        return list(self._entries)

    def peek(self, key: int) -> torch.Tensor | None:
        """Resident vectors or None. Touches no counter, no recency and no pin.

        This is what a request that already pins `key` uses to splice its vectors
        again after recompute preemption.
        """
        entry = self._entries.get(key)
        return entry.vectors if entry is not None else None

    # ------------------------------------------------------------------- lookup

    def acquire(self, key: int, request_id: str) -> Lookup:
        """Look `key` up for `request_id`. Exactly one of three things happens.

        HIT: the entry is pinned for the request and becomes most recently used.
        IN_FLIGHT: the request is attached to the encode already under way.
        MISS: the key is marked in flight with this request as owner, and the
        caller must encode and then call `complete(key, vectors)` or `fail(key)`.
        Disabled cache: always MISS, and nothing is recorded as in flight.
        """
        if not self.enabled:
            self._misses += 1
            return Lookup(LookupStatus.MISS)

        entry = self._entries.get(key)
        if entry is not None:
            self._hits += 1
            self._entries.move_to_end(key)
            self._pin(key, entry, request_id)
            return Lookup(LookupStatus.HIT, vectors=entry.vectors)

        flight = self._inflight.get(key)
        if flight is not None:
            self._coalesced += 1
            if request_id != flight.owner and request_id not in flight.waiters:
                flight.waiters.append(request_id)
            return Lookup(LookupStatus.IN_FLIGHT, owner=flight.owner)

        self._misses += 1
        self._inflight[key] = _InFlight(owner=request_id, waiters=[])
        return Lookup(LookupStatus.MISS)

    def complete(self, key: int, vectors: torch.Tensor) -> Completion:
        """Deliver the encoded vectors for `key` and try to store them.

        Ends the in-flight state whether or not the insert is accepted. Every
        request attached to the encode is returned in `waiters` (owner first)
        and, if the entry was stored, pinned. On refusal nothing is evicted and
        the caller keeps `vectors` alive for those requests itself.

        Calling this for a key that is not in flight is allowed (the owner and
        all waiters may have retired mid-encode): the entry is stored unpinned.
        """
        self._validate(vectors)
        if vectors.requires_grad:
            vectors = vectors.detach()  # same storage, no autograd graph kept alive
        if not self.enabled:
            return Completion(False, vectors, (), reason="disabled")

        flight = self._inflight.pop(key, None)
        attached = (flight.owner, *flight.waiters) if flight is not None else ()

        entry = self._entries.get(key)
        if entry is not None:
            # Already resident (a `complete` with no matching `acquire`). The
            # resident tensor wins so that every request sees one object.
            for request_id in attached:
                self._pin(key, entry, request_id)
            return Completion(True, entry.vectors, attached)

        nbytes = _nbytes(vectors)
        if nbytes > self.budget_bytes:
            self._rejected_too_large += 1
            return Completion(False, vectors, attached, reason="too_large")
        if nbytes > self.budget_bytes - self._bytes_pinned:
            self._rejected_pinned_full += 1
            return Completion(False, vectors, attached, reason="pinned_full")

        self._evict_until(self.budget_bytes - nbytes)
        entry = _Entry(vectors=vectors, nbytes=nbytes, pins=set())
        self._entries[key] = entry
        self._bytes_used += nbytes
        self._inserts += 1
        for request_id in attached:
            self._pin(key, entry, request_id)
        return Completion(True, vectors, attached)

    def fail(self, key: int) -> tuple[str, ...]:
        """Abandon the in-flight encode of `key` (the encoder raised).

        Returns every attached request, owner first, and forgets them. The
        caller decides whether to error them or `acquire` again. No-op returning
        `()` when the key is not in flight.
        """
        flight = self._inflight.pop(key, None)
        if flight is None:
            return ()
        return (flight.owner, *flight.waiters)

    # --------------------------------------------------------------------- pins

    def pin(self, key: int, request_id: str) -> bool:
        """Pin a resident entry for `request_id`. False if `key` is not resident.

        Idempotent: a request holds at most one pin per key. Does not count as
        a hit and does not refresh recency.
        """
        entry = self._entries.get(key)
        if entry is None:
            return False
        self._pin(key, entry, request_id)
        return True

    def unpin(self, key: int, request_id: str) -> bool:
        """Drop one request's pin on one key. False (and no change) if it holds none."""
        entry = self._entries.get(key)
        if entry is None or request_id not in entry.pins:
            return False
        self._unpin(key, entry, request_id)
        return True

    def release(self, request_id: str) -> list[Handoff]:
        """Request retire: drop every pin it holds and detach it from every encode.

        Safe to call twice and for a request the cache has never seen. Returns
        one `Handoff` per in-flight encode this request OWNED that still has
        waiters: the oldest waiter is the new owner and must now do the encode.
        An owned encode with no waiters is simply forgotten.
        """
        for key in list(self._pins_by_request.get(request_id, ())):
            self._unpin(key, self._entries[key], request_id)

        handoffs: list[Handoff] = []
        for key in list(self._inflight):
            flight = self._inflight[key]
            if flight.owner == request_id:
                if flight.waiters:
                    flight.owner = flight.waiters.pop(0)
                    handoffs.append(Handoff(key, flight.owner))
                else:
                    del self._inflight[key]
            elif request_id in flight.waiters:
                flight.waiters.remove(request_id)
        return handoffs

    # ----------------------------------------------------------------- eviction

    def evict(self, key: int) -> bool:
        """Drop one entry now. False if it is absent or pinned (pins always win)."""
        entry = self._entries.get(key)
        if entry is None or entry.pins:
            return False
        self._drop(key, entry)
        return True

    def clear(self) -> int:
        """Evict every unpinned entry. Returns how many were dropped."""
        victims = [k for k, e in self._entries.items() if not e.pins]
        for key in victims:
            self._drop(key, self._entries[key])
        return len(victims)

    # ------------------------------------------------------------------ metrics

    def stats(self) -> ImageCacheStats:
        return ImageCacheStats(
            hits=self._hits,
            misses=self._misses,
            coalesced=self._coalesced,
            inserts=self._inserts,
            evictions=self._evictions,
            evicted_bytes=self._evicted_bytes,
            rejected_too_large=self._rejected_too_large,
            rejected_pinned_full=self._rejected_pinned_full,
            budget_bytes=self.budget_bytes,
            bytes_used=self._bytes_used,
            bytes_pinned=self._bytes_pinned,
            entries=len(self._entries),
            pinned_entries=sum(1 for e in self._entries.values() if e.pins),
            in_flight=len(self._inflight),
        )

    def check_invariants(self) -> None:
        """O(entries) consistency check for tests. Raises AssertionError."""
        used = sum(e.nbytes for e in self._entries.values())
        pinned = sum(e.nbytes for e in self._entries.values() if e.pins)
        assert used == self._bytes_used, (used, self._bytes_used)
        assert pinned == self._bytes_pinned, (pinned, self._bytes_pinned)
        assert self._bytes_used <= self.budget_bytes, (self._bytes_used, self.budget_bytes)
        for key, entry in self._entries.items():
            assert entry.nbytes == _nbytes(entry.vectors), key
            assert key not in self._inflight, f"{key} is resident and in flight"
            for request_id in entry.pins:
                assert key in self._pins_by_request.get(request_id, ()), (key, request_id)
        for request_id, keys in self._pins_by_request.items():
            assert keys, f"empty pin set kept for {request_id!r}"
            for key in keys:
                assert request_id in self._entries[key].pins, (key, request_id)
        for key, flight in self._inflight.items():
            assert flight.owner not in flight.waiters, key
            assert len(set(flight.waiters)) == len(flight.waiters), key
        if not self.enabled:
            assert not self._entries and not self._inflight

    # ---------------------------------------------------------------- internals

    def _validate(self, vectors: torch.Tensor) -> None:
        if not isinstance(vectors, torch.Tensor):
            raise TypeError(f"vectors must be a torch.Tensor, got {type(vectors).__name__}")
        if vectors.dim() != 2 or vectors.numel() == 0:
            raise ValueError(
                f"vectors must be a non-empty [n_image_tokens, hidden] tensor, "
                f"got shape {tuple(vectors.shape)}"
            )
        if vectors.dtype != self.dtype:
            raise ValueError(f"vectors must be {self.dtype}, got {vectors.dtype}")

    def _pin(self, key: int, entry: _Entry, request_id: str) -> None:
        if request_id in entry.pins:
            return
        if not entry.pins:
            self._bytes_pinned += entry.nbytes
        entry.pins.add(request_id)
        self._pins_by_request.setdefault(request_id, set()).add(key)

    def _unpin(self, key: int, entry: _Entry, request_id: str) -> None:
        entry.pins.discard(request_id)
        if not entry.pins:
            self._bytes_pinned -= entry.nbytes
        keys = self._pins_by_request[request_id]
        keys.discard(key)
        if not keys:
            del self._pins_by_request[request_id]

    def _drop(self, key: int, entry: _Entry) -> None:
        del self._entries[key]
        self._bytes_used -= entry.nbytes
        self._evictions += 1
        self._evicted_bytes += entry.nbytes

    def _evict_until(self, target_bytes: int) -> None:
        """Evict unpinned entries, oldest first, until `bytes_used <= target_bytes`.

        The caller has already proved the target is reachable (pinned bytes fit
        under it), so running out of victims here is a bookkeeping bug.
        """
        if self._bytes_used <= target_bytes:
            return
        for key in list(self._entries):
            entry = self._entries[key]
            if entry.pins:
                continue
            self._drop(key, entry)
            if self._bytes_used <= target_bytes:
                return
        raise AssertionError("image cache: pinned-byte accounting is inconsistent")
