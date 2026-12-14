"""
FleetController: joins the router's replica pool, an orchestrator and an
autoscaler. One `tick()` does, in order:

1. `orchestrator.poll()`: advance STARTING -> READY / FAILED.
2. Admit newly READY replicas to the router pool (cold: they ramp in).
3. Finish scale-downs whose drain completed: stop the process, drop it from the pool.
4. Ask the autoscaler for a desired count; start replicas, or begin draining.

Scale-down never kills a replica with requests in flight. It is drained in the
router first (no new work), and stopped only when the router's in-flight count
for it reaches zero, or after `drain_timeout_s`, which is counted as a cut.
Which replica to remove: the one with the least in flight, newest first among
ties, because the newest has the coldest cache.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from serving.fleet.autoscaler import Autoscaler, FleetSample, ReplicaSample
from serving.fleet.orchestrator import ReplicaOrchestrator, ReplicaState
from serving.router.health import ReplicaPool, ReplicaStatus, ReplicaTarget


class _RateEWMA:
    """Smoothed rate of a monotonically increasing counter."""

    def __init__(self, counter: Callable[[], int], now: float, tau_s: float):
        self.counter, self.tau_s = counter, tau_s
        self.last_n, self.last_t, self.rate = counter(), now, 0.0

    def update(self, now: float) -> float:
        n = self.counter()
        if now > self.last_t:
            alpha = min(1.0, (now - self.last_t) / self.tau_s)
            self.rate = (1 - alpha) * self.rate + alpha * (n - self.last_n) / (now - self.last_t)
        self.last_n, self.last_t = n, now
        return self.rate


@dataclass
class FleetEvent:
    at: float
    kind: str
    replica_id: str
    detail: str = ""


@dataclass
class FleetController:
    pool: ReplicaPool
    orchestrator: ReplicaOrchestrator
    autoscaler: Autoscaler
    arrival_rps: Callable[[], float] = lambda: 0.0
    rejected_rps: Callable[[], float] = lambda: 0.0
    time_fn: Callable[[], float] = time.monotonic
    drain_timeout_s: float = 120.0
    ramp_new: bool = True
    events: list[FleetEvent] = field(default_factory=list)
    _draining: dict[str, float] = field(default_factory=dict)
    cut_by_timeout: int = 0

    def _emit(self, kind: str, rid: str, detail: str = "") -> None:
        self.events.append(FleetEvent(self.time_fn(), kind, rid, detail))

    def adopt_existing(self) -> None:
        """Put already-READY replicas in the pool without ramp (a static fleet's start)."""
        self.orchestrator.poll()
        for r in self.orchestrator.current():
            if r.state is ReplicaState.READY and r.replica_id not in self.pool:
                self.pool.add_target(ReplicaTarget(r.replica_id, r.url), ramp=False)

    def sample(self, now: float) -> FleetSample:
        reps = []
        for info in self.orchestrator.current():
            if info.replica_id in self._draining:
                continue
            ready = info.state is ReplicaState.READY and info.replica_id in self.pool
            load = self.pool.get(info.replica_id).load if ready else None
            if load is None:
                reps.append(ReplicaSample(ready=ready,
                                          waiting=0,
                                          running=self.pool.get(info.replica_id).inflight
                                          if ready else 0))
            else:
                reps.append(ReplicaSample(True, load.waiting, load.running,
                                          load.kv_utilization))
        return FleetSample(now, tuple(reps), self.arrival_rps(), self.rejected_rps())

    def tick(self, *, poll: bool = True) -> dict[str, Any]:
        """One control step. `poll=False` when the caller already polled the
        orchestrator off the event loop (see `run_controller`)."""
        now = self.time_fn()
        orch = self.orchestrator
        if poll:
            orch.poll()

        for info in orch.current():
            if info.state is ReplicaState.READY and info.replica_id not in self.pool:
                self.pool.add_target(ReplicaTarget(info.replica_id, info.url),
                                     ramp=self.ramp_new)
                self._emit("ready", info.replica_id, f"cold start {info.cold_start_s:.1f}s")
        for rid in [r for r in self.pool.replicas if r not in
                    {i.replica_id for i in orch.current()} and r not in self._draining]:
            # Died under us (FAILED): the pool must not keep routing to it.
            rt = self.pool.get(rid)
            if rt.inflight == 0:
                self.pool.remove_target(rid)
            else:
                self.pool.quarantine(rid, "orchestrator reports it gone")
            self._emit("lost", rid)

        for rid, since in list(self._draining.items()):
            rt = self.pool.replicas.get(rid)
            inflight = rt.inflight if rt else 0
            if inflight == 0 or now - since > self.drain_timeout_s:
                if inflight:
                    self.cut_by_timeout += inflight
                orch.stop(rid)
                if rt is not None and inflight == 0:
                    self.pool.remove_target(rid)
                del self._draining[rid]
                self._emit("stopped", rid, f"after {now - since:.1f}s drain, cut {inflight}")

        decision = self.autoscaler.decide(self.sample(now))
        n = decision.current
        if decision.desired > n:
            for _ in range(min(decision.desired - n, orch.capacity() - len(orch.current()))):
                info = orch.start()
                self._emit("start", info.replica_id, decision.reason)
        elif decision.desired < n:
            for rid in self._pick_victims(n - decision.desired):
                self.pool.drain(rid, "scale down")
                self._draining[rid] = now
                self._emit("drain", rid, decision.reason)
        return {"now": now, "current": n, "desired": decision.desired,
                "signal": decision.signal_value, "reason": decision.reason}

    def _pick_victims(self, k: int) -> list[str]:
        cands = []
        for order, info in enumerate(self.orchestrator.current()):
            rid = info.replica_id
            if rid in self._draining:
                continue
            if info.state is ReplicaState.STARTING:
                # Cheapest to remove: nothing in flight, nothing cached.
                cands.append((-1, -order, rid))
                continue
            rt = self.pool.replicas.get(rid)
            if rt is None or rt.status is not ReplicaStatus.HEALTHY:
                continue
            cands.append((rt.inflight, -order, rid))
        cands.sort()
        return [rid for _, _, rid in cands[:k]]

    def snapshot(self) -> dict[str, Any]:
        return {
            "replicas": [{"id": r.replica_id, "state": r.state.value, "slot": r.slot,
                          "cold_start_s": r.cold_start_s}
                         for r in self.orchestrator.current()],
            "draining": list(self._draining),
            "cut_by_drain_timeout": self.cut_by_timeout,
            "events": len(self.events),
            "autoscaler": self.autoscaler.config.__dict__,
        }


async def run_controller(ctl: FleetController, interval_s: float = 1.0,
                         received: Callable[[], int] | None = None,
                         rejected: Callable[[], int] | None = None) -> None:
    """
    The controller loop for a live router. `orchestrator.poll()` may block on
    health requests, so it runs in a thread; `tick()` mutates the router's pool,
    so it runs on the event loop, where the request handlers also touch the pool.

    `received` is the router's request counter; its rate (EWMA, ~10 s) feeds the
    `rate` signal. `rejected` counts requests the router turned away; its rate
    (EWMA, ~3 s, because shedding is the urgent case) feeds `queue_shed`.
    """
    import asyncio

    last_n, last_t, rate = (received() if received else 0), ctl.time_fn(), 0.0
    ctl.arrival_rps = lambda: rate
    ewma = _RateEWMA(rejected, ctl.time_fn(), tau_s=3.0) if rejected else None
    if ewma is not None:
        ctl.rejected_rps = lambda: ewma.rate
    while True:
        try:
            await asyncio.to_thread(ctl.orchestrator.poll)
            if received is not None:
                n, t = received(), ctl.time_fn()
                if t > last_t:
                    alpha = min(1.0, (t - last_t) / 10.0)
                    rate = (1 - alpha) * rate + alpha * (n - last_n) / (t - last_t)
                last_n, last_t = n, t
            if ewma is not None:
                ewma.update(ctl.time_fn())
            ctl.tick(poll=False)
        except Exception as exc:  # noqa: BLE001 — a control loop that dies stops scaling
            ctl.events.append(FleetEvent(ctl.time_fn(), "controller_error", "", repr(exc)))
        await asyncio.sleep(interval_s)
