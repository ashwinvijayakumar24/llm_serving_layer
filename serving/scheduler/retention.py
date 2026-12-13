"""
Phase 3: what to do with an agent session's KV while it waits on a tool.

An agent session is a loop: an LLM call over the whole history, a tool call,
a wait, the tool's result appended, the next call. Between calls the session's
KV is idle and the scheduler must choose what to do with it:

    DROP      leave it in the prefix cache as evictable (today's behaviour). Free
              if nothing needs the memory; a full recompute if something did.
    PIN       hold it, unevictable, for up to a TTL. No recompute and no copy,
              but the memory serves nobody while the tool runs.
    OFFLOAD   copy it to pinned host memory, AND leave it in the prefix cache as
              evictable. On return, copy back only the blocks that were evicted.
    ADAPTIVE  choose one of the three per session with a cost model.

This is InferCept's preserve / discard / swap decision (Abhyankar et al., ICML
2024), and Continuum's TTL pinning. The implementation here is our own, built
on two mechanisms the scheduler already has:

* PIN reuses the P/D lease idea: the finished request's `SequenceBlocks` is not
  freed. Its references make every block `users > 0`, so the radix cache cannot
  evict them. When the next turn is admitted it takes its own references through
  the normal prefix-cache lookup, and only then is the pin released.
* OFFLOAD reuses swap preemption's `SwapOut` / `SwapIn` ops, and the ordering
  rule in scheduler/output.py: the copy is recorded before the blocks are
  freed, and replayed before any forward pass writes to them. The restore goes
  INTO the prefix cache: missing blocks are allocated, copied back from host,
  and inserted into the trie, so the returning request's ordinary cache lookup
  finds the whole history. There is no special resume path.

The cost model (ADAPTIVE) compares three expected costs in GPU-milliseconds for
a session with L history tokens and predicted wait W seconds, under memory
pressure p (pool utilisation, excluding this session):

    DROP     p_evict * recompute_ms(L)             p_evict = p (see below)
    PIN      (L / pool_tokens) * W * 1000 * p      memory idle for W, valued by scarcity
    OFFLOAD  copy_ms(L) + p_evict * copy_ms(L)     out always; in only if evicted

`p_evict = p` is a deliberately simple proxy: the fuller the pool, the more
likely an idle evictable session is gone by the time it returns. It is the
model's weakest assumption and the benchmark is what tests it.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from serving.scheduler.output import ReleaseSwap, SwapIn, SwapOut

if TYPE_CHECKING:
    from serving.memory.blocks import SequenceBlocks
    from serving.scheduler.preemption import SwapTicket
    from serving.scheduler.scheduler import Request, Scheduler


class Retention(StrEnum):
    DROP = "drop"
    PIN = "pin"
    OFFLOAD = "offload"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class CostModel:
    """
    Coefficients in milliseconds. Defaults are for Llama 3.1 8B on H200:
    prefill ~ 0.05 ms/token at this project's chunk sizes, and KV is 128 KiB per
    token (32 layers x 8 KV heads x 128 dims x 2 (K, V) x 2 bytes), which at
    ~25 GB/s effective pinned-memory PCIe is ~0.005 ms/token each way. Replace
    them with fitted values for another model or GPU.
    """

    prefill_ms_base: float = 5.0
    prefill_ms_per_token: float = 0.05
    copy_ms_per_token: float = 0.005

    def recompute_ms(self, tokens: int) -> float:
        return self.prefill_ms_base + self.prefill_ms_per_token * tokens

    def copy_ms(self, tokens: int) -> float:
        return self.copy_ms_per_token * tokens


@dataclass(frozen=True)
class RetentionConfig:
    policy: Retention = Retention.DROP
    pin_ttl_s: float = 5.0
    """Fixed PIN arm: hold for this long. ADAPTIVE pins for predicted wait x pin_slack."""
    pin_slack: float = 2.0
    max_pin_ttl_s: float = 60.0
    max_pinned_fraction: float = 0.5
    """Never pin more than this share of the pool; past it, PIN degrades to DROP.
    Without a cap, pins can starve active requests of memory for a whole TTL."""
    offload_max_age_s: float = 600.0
    default_wait_s: float = 2.0
    cost: CostModel = field(default_factory=CostModel)


@dataclass
class SessionState:
    session_id: str
    history: tuple[int, ...]
    """Token ids whose KV was computed by the last turn: prompt + output, trimmed
    to the block table's token count (the final sampled token has no KV yet)."""
    retired_at: float
    choice: Retention
    tool: str | None = None
    predicted_wait_s: float = 0.0
    pin: SequenceBlocks | None = None
    pin_expires: float = math.inf
    ticket: SwapTicket | None = None
    returned_at: float | None = None


class WaitPredictor:
    """Median of the last 64 observed waits per tool name; a client hint wins."""

    def __init__(self, default_s: float) -> None:
        self.default_s = default_s
        self._obs: dict[str, deque[float]] = {}

    def observe(self, tool: str | None, wait_s: float) -> None:
        self._obs.setdefault(tool or "", deque(maxlen=64)).append(wait_s)

    def predict(self, tool: str | None, hint_s: float | None) -> float:
        if hint_s is not None:
            return max(0.0, hint_s)
        obs = self._obs.get(tool or "")
        return statistics.median(obs) if obs else self.default_s


@dataclass
class RetentionStats:
    retired_sessions: int = 0
    by_choice: dict[str, int] = field(default_factory=lambda: {r.value: 0 for r in Retention})
    pins_capped: int = 0
    pins_expired: int = 0
    pins_consumed: int = 0
    pinned_block_seconds: float = 0.0
    offload_full: int = 0
    offload_blocks_out: int = 0
    offload_blocks_in: int = 0
    offload_bytes_out: int = 0
    offload_bytes_in: int = 0
    offload_expired: int = 0
    resumes: int = 0
    resume_history_blocks: int = 0
    resume_cached_blocks: int = 0
    resume_recomputed_tokens: int = 0
    resume_full_hits: int = 0
    offload_restore_not_needed: int = 0
    """Offloaded sessions that came back with every block still in the GPU cache."""

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["resume_block_hit_rate"] = (self.resume_cached_blocks / self.resume_history_blocks
                                      if self.resume_history_blocks else 0.0)
        return d


class RetentionManager:
    """
    Owns per-session retention. The scheduler calls four hooks:

        on_arrival(req)        a request joins the queue (records the observed wait)
        before_admit()         restore offloaded sessions that are about to be admitted
        on_admitted(req)       the request took its prefix-cache references: release its pin
        on_retire(req) -> bool a turn finished; True means "I kept the blocks, do not free"

    plus `tick()` once per step for TTL expiry and memory-time accounting.
    """

    def __init__(self, sched: Scheduler, config: RetentionConfig | None = None) -> None:
        self.s = sched
        self.config = config or RetentionConfig()
        self.sessions: dict[str, SessionState] = {}
        self.predictor = WaitPredictor(self.config.default_wait_s)
        self.stats = RetentionStats()
        self._last_tick: float | None = None

    # -- accounting helpers -------------------------------------------------

    @property
    def pinned_blocks(self) -> int:
        return sum(len(st.pin.block_ids) for st in self.sessions.values() if st.pin is not None)

    def _pressure(self, exclude_blocks: int = 0) -> float:
        a = self.s.allocator
        used = max(0, a.num_used - exclude_blocks)
        return min(1.0, used / a.num_blocks)

    # -- the decision -------------------------------------------------------

    def costs(self, tokens: int, wait_s: float, pressure: float,
              pool_tokens: int | None = None) -> dict[Retention, float]:
        c = self.config.cost
        if pool_tokens is None:
            pool_tokens = self.s.allocator.num_blocks * self.s.allocator.block_size
        p_evict = pressure
        return {
            Retention.DROP: p_evict * c.recompute_ms(tokens),
            Retention.PIN: (tokens / pool_tokens) * wait_s * 1000.0 * pressure,
            Retention.OFFLOAD: c.copy_ms(tokens) + p_evict * c.copy_ms(tokens),
        }

    def decide(self, req: Request, tokens: int, n_blocks: int, wait_s: float) -> Retention:
        pol = self.config.policy
        if pol is not Retention.ADAPTIVE:
            return pol
        costs = self.costs(tokens, wait_s, self._pressure(exclude_blocks=n_blocks))
        if wait_s > self.config.max_pin_ttl_s:
            costs.pop(Retention.PIN)
        return min(costs, key=costs.get)

    # -- hooks --------------------------------------------------------------

    def on_retire(self, req: Request) -> bool:
        from serving.scheduler.preemption import SwapSpaceFull
        from serving.scheduler.scheduler import RequestState

        if (req.session_id is None or not req.session_returns
                or req.state != RequestState.FINISHED
                or req.blocks is None or req.blocks.is_freed):
            return False
        now = self.s.clock()
        old = self.sessions.get(req.session_id)
        if old is not None and old.pin is req.blocks:
            return True                     # `_retire` is idempotent; so is this
        if old is not None:
            del self.sessions[req.session_id]
            self._release(old)
        n = req.blocks.num_tokens
        history = tuple((list(req.prompt_ids) + list(req.output_ids))[:n])
        nb = len(req.blocks.block_ids)
        wait = self.predictor.predict(req.tool, req.expected_wait_s)
        choice = self.decide(req, n, nb, wait)
        st = SessionState(req.session_id, history, now, choice, req.tool, wait)
        self.stats.retired_sessions += 1
        kept = False

        if choice is Retention.PIN:
            cap = self.config.max_pinned_fraction * self.s.allocator.num_blocks
            if self.pinned_blocks + nb > cap:
                self.stats.pins_capped += 1
                st.choice = Retention.DROP
            else:
                ttl = (self.config.pin_ttl_s if self.config.policy is Retention.PIN
                       else min(self.config.max_pin_ttl_s, wait * self.config.pin_slack))
                st.pin = req.blocks
                st.pin_expires = now + ttl
                kept = True
        elif choice is Retention.OFFLOAD:
            ledger = self.s._swap_space()
            try:
                st.ticket = ledger.reserve(f"session:{req.session_id}", req.blocks)
            except SwapSpaceFull:
                self.stats.offload_full += 1
                st.choice = Retention.DROP
            else:
                # Recorded before the scheduler frees these blocks; replayed
                # before the next forward pass writes to any of them.
                self.s._pending_ops.append(SwapOut(st.ticket.key, tuple(req.blocks.block_ids)))
                self.stats.offload_blocks_out += nb
                self.stats.offload_bytes_out += st.ticket.nbytes

        self.stats.by_choice[st.choice.value] += 1
        self.sessions[req.session_id] = st
        return kept

    def on_arrival(self, req: Request) -> None:
        st = self.sessions.get(req.session_id) if req.session_id else None
        if st is None:
            return
        now = self.s.clock()
        st.returned_at = now
        self.predictor.observe(st.tool, now - st.retired_at)
        req.resume_history_blocks = len(st.history) // self.s.allocator.block_size

    def before_admit(self) -> int:
        """
        Restore the evicted tail of offloaded sessions whose next turn is waiting.

        Only requests within the next batch's worth of the queue head: restoring
        for a request that will wait many steps just gives the blocks a chance to
        be evicted again.
        """
        cache = self.s.prefix_cache
        if cache is None or not cache.enabled:
            return 0
        bs = self.s.allocator.block_size
        restored = 0
        for req in self.s.waiting[: self.s.config.max_batch_size]:
            st = self.sessions.get(req.session_id) if req.session_id else None
            if st is None or st.ticket is None or st.returned_at is None:
                continue
            n_full = min(len(st.history) // bs, st.ticket.num_blocks)
            # Match as the returning request will: its prompt continues past the
            # history. `match` never covers a prompt's final block (one token
            # must remain to compute), so matching the bare history would report
            # its last block missing and copy it back for nothing.
            hit = cache.match(st.history[: n_full * bs] + (0,))
            first = len(hit.block_ids)
            k = n_full - first
            if k <= 0:
                self.stats.offload_restore_not_needed += 1
                self._release_ticket(st)
                continue
            # Hold the matched blocks while making room. `reserve` evicts LRU
            # leaves with no users, and without our references the matched path
            # itself is eligible: the restore would then be inserted under a
            # prefix whose blocks were freed, and possibly handed back to us by
            # `allocate`. That is cross-position KV corruption with no error.
            a = self.s.allocator
            a.incref(hit.block_ids)
            try:
                if not cache.reserve(k, watermark=False):
                    continue                    # no room yet; try next step
                new = a.allocate(k)
                self.s._pending_ops.append(SwapIn(st.ticket.key, tuple(new), first))
                cache.insert(st.history[: n_full * bs], list(hit.block_ids) + new)
                # The trie now holds its own reference on each new block; drop
                # ours so they are ordinary cached blocks (evictable, MRU).
                a.free(new)
            finally:
                a.free(hit.block_ids)
            self.stats.offload_blocks_in += k
            self.stats.offload_bytes_in += k * (st.ticket.nbytes // max(1, st.ticket.num_blocks))
            restored += 1
            self._release_ticket(st)
        return restored

    def on_admitted(self, req: Request) -> None:
        if not req.session_id:
            return
        st = self.sessions.get(req.session_id)
        if st is None or st.returned_at is None:
            return
        hist_blocks = getattr(req, "resume_history_blocks", 0)
        cached = req.cached_blocks or 0
        self.stats.resumes += 1
        self.stats.resume_history_blocks += hist_blocks
        self.stats.resume_cached_blocks += min(cached, hist_blocks)
        self.stats.resume_recomputed_tokens += max(0, hist_blocks - cached) \
            * self.s.allocator.block_size
        self.stats.resume_full_hits += cached >= hist_blocks
        if st.pin is not None:
            self.stats.pins_consumed += 1
        self._release(st)
        del self.sessions[req.session_id]

    def tick(self) -> None:
        now = self.s.clock()
        if self._last_tick is not None:
            self.stats.pinned_block_seconds += self.pinned_blocks * (now - self._last_tick)
        self._last_tick = now
        for sid, st in list(self.sessions.items()):
            if st.pin is not None and now >= st.pin_expires:
                # The TTL ran out: the blocks stay in the prefix cache, evictable.
                # A pin that expires degrades to DROP; it does not discard the KV.
                st.pin.free()
                st.pin = None
                self.stats.pins_expired += 1
            if st.ticket is not None and now - st.retired_at > self.config.offload_max_age_s:
                self._release_ticket(st)
                self.stats.offload_expired += 1
            if st.pin is None and st.ticket is None and st.returned_at is None \
                    and now - st.retired_at > self.config.offload_max_age_s:
                del self.sessions[sid]

    # -- release ------------------------------------------------------------

    def _release_ticket(self, st: SessionState) -> None:
        if st.ticket is not None:
            if self.s._swap is not None and self.s._swap.release(st.ticket):
                self.s._pending_ops.append(ReleaseSwap(st.ticket.key))
            st.ticket = None

    def _release(self, st: SessionState) -> None:
        if st.pin is not None:
            st.pin.free()
            st.pin = None
        self._release_ticket(st)

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy": self.config.policy.value,
            "pin_ttl_s": self.config.pin_ttl_s,
            "max_pinned_fraction": self.config.max_pinned_fraction,
            "sessions_tracked": len(self.sessions),
            "pinned_blocks": self.pinned_blocks,
            **self.stats.as_dict(),
        }
