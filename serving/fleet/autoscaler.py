"""
The autoscaler: a pure decision rule. Metrics in, desired replica count out.

It knows nothing about processes, pods or HTTP. `FleetController` feeds it
samples and applies its answer through whichever orchestrator it was given.
That is what makes "the policy measured on GPUs is the one deployed on
Kubernetes" a statement about one piece of code.

The rule is the Kubernetes HPA's proportional rule, applied to a signal of our
choosing:

    desired = ceil(n * signal / target)

- **Scale up at once** (after `up_cooldown_s` since the last scale-up). Being
  late to scale up costs SLO violations; being early costs a few GPU-minutes.
- **Scale down slowly**: to the HIGHEST desired count seen over the last
  `down_window_s`, and only after `down_cooldown_s` since any change. This is
  the HPA's stabilisation window. Without it, the dip between two bursts
  removes a replica that the second burst then waits a full cold start for.
- A `tolerance` band around the target suppresses flapping on noise.

Signals (the experiment is which one leads TTFT p99 by the most time):

    queue   mean replica-reported WAITING requests per ready replica. Requests
            that the replica has accepted but cannot yet schedule. A direct
            measure of "this replica is behind".
    kv      mean replica-reported KV block utilisation. Rises before the queue
            does when requests are long, because memory fills before slots do.
    queue_shed
            queue, plus requests the router TURNED AWAY: each rejection in the
            last `shed_weight_s` seconds counts as one more waiting request.
            Job 17082859 showed why: replicas cap their queues and shed the
            overflow, so plain queue depth plateaus at the cap while hundreds
            of requests are rejected, and the queue arm scaled up once.
    rate    arrival rate per replica (requests/s). The KEDA-on-request-rate
            baseline: blind to request size.
    static  never changes; the static-min and static-max arms.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

Signal = Literal["queue", "queue_shed", "kv", "rate", "static"]


@dataclass(frozen=True)
class ReplicaSample:
    ready: bool
    waiting: int = 0
    running: int = 0
    kv_utilization: float = 0.0


@dataclass(frozen=True)
class FleetSample:
    now: float
    replicas: tuple[ReplicaSample, ...]
    """Every replica that exists, ready or starting. Starting ones count toward
    n (they are already paid for) but contribute no load reading."""
    arrival_rps: float = 0.0
    rejected_rps: float = 0.0
    """Requests/s the router turned away (429/503), smoothed. queue_shed only."""


@dataclass(frozen=True)
class AutoscalerConfig:
    signal: Signal = "queue"
    target: float = 4.0
    """Signal value one replica should sit at. queue: waiting requests;
    kv: utilisation fraction; rate: requests/s per replica."""
    min_replicas: int = 1
    max_replicas: int = 8
    tolerance: float = 0.1
    up_cooldown_s: float = 15.0
    down_cooldown_s: float = 60.0
    down_window_s: float = 120.0
    shed_weight_s: float = 1.0
    """queue_shed: seconds of rejections that count as waiting requests."""
    max_step_up: int = 4
    """Most replicas added in one decision: a guard against a single bad reading."""

    def __post_init__(self) -> None:
        if not 1 <= self.min_replicas <= self.max_replicas:
            raise ValueError("need 1 <= min_replicas <= max_replicas")
        if self.signal != "static" and self.target <= 0:
            raise ValueError("target must be > 0")


@dataclass
class Decision:
    now: float
    current: int
    desired: int
    signal_value: float | None
    reason: str


@dataclass
class Autoscaler:
    config: AutoscalerConfig = field(default_factory=AutoscalerConfig)
    last_up: float = -math.inf
    last_change: float = -math.inf
    history: deque = field(default_factory=deque)
    decisions: list[Decision] = field(default_factory=list)

    def signal_value(self, s: FleetSample) -> float | None:
        ready = [r for r in s.replicas if r.ready]
        cfg = self.config
        if cfg.signal == "static":
            return None
        if cfg.signal == "rate":
            n = max(1, len(s.replicas))
            return s.arrival_rps / n
        if not ready:
            return None
        if cfg.signal == "queue":
            return sum(r.waiting for r in ready) / len(ready)
        if cfg.signal == "queue_shed":
            shed = s.rejected_rps * cfg.shed_weight_s
            return (sum(r.waiting for r in ready) + shed) / len(ready)
        return sum(r.kv_utilization for r in ready) / len(ready)

    def decide(self, s: FleetSample) -> Decision:
        cfg = self.config
        n = len(s.replicas)
        clamp = lambda k: max(cfg.min_replicas, min(cfg.max_replicas, k))  # noqa: E731
        value = self.signal_value(s)

        if cfg.signal == "static" or value is None or n == 0:
            desired = clamp(n if n else cfg.min_replicas)
            why = "static" if cfg.signal == "static" else "no reading; hold"
            return self._record(s.now, n, desired, value, why)

        ratio = value / cfg.target
        if abs(ratio - 1.0) <= cfg.tolerance:
            raw = n
        else:
            raw = math.ceil(n * ratio)
        raw = clamp(raw)
        self.history.append((s.now, raw))
        while self.history and self.history[0][0] < s.now - cfg.down_window_s:
            self.history.popleft()

        if raw > n:
            if s.now - self.last_up < cfg.up_cooldown_s:
                return self._record(s.now, n, n, value, "up: cooling down")
            desired = min(raw, n + cfg.max_step_up)
            self.last_up = self.last_change = s.now
            return self._record(s.now, n, desired, value, f"up: {value:.2f} vs {cfg.target}")

        # Scale down only to the max demand seen over the window.
        windowed = max(k for _, k in self.history)
        if windowed < n and s.now - self.last_change >= cfg.down_cooldown_s:
            self.last_change = s.now
            return self._record(s.now, n, windowed, value,
                                f"down: window max {windowed} < {n}")
        return self._record(s.now, n, n, value, "hold")

    def _record(self, now, n, desired, value, why) -> Decision:
        d = Decision(now, n, desired, value, why)
        self.decisions.append(d)
        return d
