"""Phase 2 fleet: autoscaler rule, controller lifecycle, orchestrators, new policies."""

from __future__ import annotations

import sys
import time

import pytest

from serving.fleet.autoscaler import Autoscaler, AutoscalerConfig, FleetSample, ReplicaSample
from serving.fleet.controller import FleetController
from serving.fleet.orchestrator import InMemoryOrchestrator, ProcessOrchestrator, ReplicaState
from serving.router.health import HealthConfig, ReplicaLoad, ReplicaPool, ReplicaTarget
from serving.router.policy import (
    BoundedLoadHash,
    ConsistentHash,
    LoadScored,
    ReplicaView,
    RouteRequest,
    build_policy,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def sample(now, waits, starting=0, rps=0.0):
    reps = tuple(ReplicaSample(True, w) for w in waits) + (ReplicaSample(False),) * starting
    return FleetSample(now, reps, rps)


# -- autoscaler ---------------------------------------------------------------


def test_scales_up_proportionally_and_at_once():
    a = Autoscaler(AutoscalerConfig(signal="queue", target=4, max_replicas=8))
    d = a.decide(sample(0, [12, 12]))           # 3x target on 2 replicas -> 6
    assert d.desired == 6


def test_up_cooldown_blocks_a_second_jump():
    a = Autoscaler(AutoscalerConfig(signal="queue", target=4, up_cooldown_s=15))
    assert a.decide(sample(0, [8])).desired == 2
    assert a.decide(sample(5, [8, 8])).desired == 2          # cooling down
    assert a.decide(sample(20, [8, 8])).desired == 4


def test_scale_down_waits_for_window_max_and_cooldown():
    cfg = AutoscalerConfig(signal="queue", target=4, down_cooldown_s=60, down_window_s=120,
                           up_cooldown_s=0)
    a = Autoscaler(cfg)
    a.decide(sample(0, [16, 16]))                               # wants 8
    # demand collapses, but the window still remembers 8
    assert a.decide(sample(70, [0] * 8)).desired == 8
    # after the window passes and the cooldown has elapsed, it may drop
    assert a.decide(sample(200, [0] * 8)).desired == 1


def test_tolerance_band_holds():
    a = Autoscaler(AutoscalerConfig(signal="queue", target=4, tolerance=0.1))
    assert a.decide(sample(0, [4.3, 4.3])).desired == 2


def test_static_and_rate_signals():
    s = Autoscaler(AutoscalerConfig(signal="static", min_replicas=3, max_replicas=3))
    assert s.decide(sample(0, [100])).desired == 3
    r = Autoscaler(AutoscalerConfig(signal="rate", target=5))
    assert r.decide(sample(0, [0, 0], rps=30)).desired == 6   # 15 rps/replica vs 5


def test_queue_shed_sees_demand_that_queue_depth_hides():
    # Job 17082859: replicas cap their queue at ~2 and shed the rest, so the
    # queue signal reads "on target" while requests are being turned away.
    capped = FleetSample(0, (ReplicaSample(True, 2), ReplicaSample(True, 2)), 0.0, 10.0)
    q = Autoscaler(AutoscalerConfig(signal="queue", target=2, max_replicas=8))
    assert q.decide(capped).desired == 2                      # blind: holds
    qs = Autoscaler(AutoscalerConfig(signal="queue_shed", target=2, max_replicas=8))
    d = qs.decide(capped)                                     # (4 + 10) / 2 = 7 per replica
    assert d.signal_value == 7.0 and d.desired == 6           # ceil(2*3.5)=7, capped by step 4
    calm = FleetSample(0, (ReplicaSample(True, 2), ReplicaSample(True, 2)), 0.0, 0.0)
    assert Autoscaler(AutoscalerConfig(signal="queue_shed", target=2)).decide(calm).desired == 2


def test_rejected_rate_reaches_the_sample_and_is_smoothed():
    from serving.fleet.controller import _RateEWMA

    clock, n = Clock(), [0]
    e = _RateEWMA(lambda: n[0], clock(), tau_s=3.0)
    clock.t += 3.0
    n[0] = 30
    assert e.update(clock()) == pytest.approx(10.0)           # full step after tau
    clock.t += 1.0
    assert e.update(clock()) == pytest.approx(10.0 * 2 / 3)   # no new rejections: decays
    pool = ReplicaPool([], HealthConfig())
    ctl = FleetController(pool, InMemoryOrchestrator(max_replicas=2),
                          Autoscaler(AutoscalerConfig(signal="queue_shed")),
                          rejected_rps=lambda: 4.0)
    assert ctl.sample(0.0).rejected_rps == 4.0


def test_starting_replicas_count_but_report_nothing():
    a = Autoscaler(AutoscalerConfig(signal="queue", target=4, up_cooldown_s=0))
    # one ready replica at 2x target, one starting: n=2 -> desired 4
    assert a.decide(sample(0, [8], starting=1)).desired == 4


# -- pool membership ----------------------------------------------------------


def test_pool_add_ramps_and_remove_refuses_inflight():
    clk = Clock()
    purged = []
    pool = ReplicaPool([], HealthConfig(ramp_seconds=30), time_fn=clk,
                       on_quarantine=purged.append)
    pool.add_target(ReplicaTarget("a", "http://a"))
    assert pool.views()[0].weight < 1.0
    pool.acquire("a")
    with pytest.raises(RuntimeError):
        pool.remove_target("a")
    pool.release("a")
    pool.remove_target("a")
    assert "a" not in pool and purged == ["a"]


def test_reported_load_reaches_the_view():
    pool = ReplicaPool([ReplicaTarget("a", "http://a")])
    load = ReplicaLoad.from_health({"scheduler": {"waiting": 3, "running": 5,
                                                  "block_utilization": 0.7}}, 1.0)
    pool.on_load_report("a", load)
    v = pool.views()[0]
    assert v.queue_depth == 8 and v.kv_utilization == 0.7
    assert ReplicaLoad.from_health({"status": "ok"}, 1.0) is None


# -- controller ---------------------------------------------------------------


def make_controller(cfg: AutoscalerConfig, start_delay=30.0, initial=1):
    clk = Clock()
    orch = InMemoryOrchestrator(max_replicas=cfg.max_replicas, start_delay_s=start_delay,
                                time_fn=clk)
    pool = ReplicaPool([], HealthConfig(ramp_seconds=10), time_fn=clk)
    for _ in range(initial):
        orch.start()
    clk.t += start_delay
    ctl = FleetController(pool, orch, Autoscaler(cfg), time_fn=clk)
    ctl.adopt_existing()
    return clk, orch, pool, ctl


def test_controller_scale_up_waits_for_cold_start_then_admits_ramped():
    cfg = AutoscalerConfig(signal="queue", target=2, max_replicas=4, up_cooldown_s=0)
    clk, orch, pool, ctl = make_controller(cfg)
    pool.on_load_report("r0", ReplicaLoad(6, 4, 0.9, clk()))
    out = ctl.tick()
    assert out["desired"] == 3 and len(orch.current()) == 3
    assert len(pool.replicas) == 1                       # new ones still STARTING
    clk.t += 31
    pool.on_load_report("r0", ReplicaLoad(2, 4, 0.9, clk()))
    ctl.tick()
    assert set(pool.replicas) == {"r0", "r1", "r2"}
    assert pool.views()[1].weight < 1.0                  # admitted cold
    assert all(i.cold_start_s == pytest.approx(31) for i in orch.current()[1:])


def test_controller_scale_down_drains_before_stopping():
    cfg = AutoscalerConfig(signal="queue", target=4, max_replicas=4, up_cooldown_s=0,
                           down_cooldown_s=0, down_window_s=0)
    clk, orch, pool, ctl = make_controller(cfg, initial=3)
    for rid in pool.replicas:
        pool.on_load_report(rid, ReplicaLoad(0, 1, 0.1, clk()))
    pool.acquire("r0")
    pool.acquire("r2")
    pool.acquire("r2")
    clk.t += 1
    out = ctl.tick()
    assert out["desired"] == 1
    # r1 has nothing in flight -> drained and stopped next tick; r0 (1 in flight)
    # is the second victim and must NOT be stopped while it has work.
    assert set(ctl._draining) == {"r1", "r0"}
    clk.t += 1
    ctl.tick()
    assert orch.replicas["r1"].state is ReplicaState.STOPPED
    assert orch.replicas["r0"].state is ReplicaState.READY
    pool.release("r0")
    clk.t += 1
    ctl.tick()
    assert orch.replicas["r0"].state is ReplicaState.STOPPED
    assert set(pool.replicas) == {"r2"} and ctl.cut_by_timeout == 0


def test_controller_drain_timeout_counts_cuts():
    cfg = AutoscalerConfig(signal="static", min_replicas=1, max_replicas=2)
    clk, orch, pool, ctl = make_controller(cfg, initial=2)
    ctl.drain_timeout_s = 5
    pool.acquire("r1")
    ctl._draining["r1"] = clk()
    pool.drain("r1")
    clk.t += 6
    ctl.tick()
    assert ctl.cut_by_timeout == 1 and orch.replicas["r1"].state is ReplicaState.STOPPED


# -- process orchestrator (real processes, CPU) --------------------------------


def test_process_orchestrator_starts_health_checks_and_stops(tmp_path):
    cmd = f"{sys.executable} -m http.server {{port}} --bind 127.0.0.1"
    orch = ProcessOrchestrator(
        cmd, slots=["0", "0"], base_port=18731, log_dir=tmp_path,
        health_check=lambda url: _ok(url), start_timeout_s=20,
    )
    try:
        a = orch.start()
        b = orch.start()
        with pytest.raises(RuntimeError):
            orch.start()                                   # both slots used
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and any(
                r.state is ReplicaState.STARTING for r in orch.current()):
            orch.poll()
            time.sleep(0.2)
        assert {r.state for r in orch.current()} == {ReplicaState.READY}
        assert a.url != b.url
        orch.stop(a.replica_id)
        assert orch.replicas[a.replica_id].state is ReplicaState.STOPPING
        with pytest.raises(RuntimeError):
            orch.start()                                   # slot held until it exits
        deadline = time.monotonic() + 20
        while orch.replicas[a.replica_id].state is not ReplicaState.STOPPED \
                and time.monotonic() < deadline:
            orch.poll()
            time.sleep(0.1)
        assert orch.replicas[a.replica_id].state is ReplicaState.STOPPED
        c = orch.start()                                   # slot freed
        assert c.slot == "0"
    finally:
        orch.shutdown()


def _ok(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url + "/", timeout=1) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


# -- policies -----------------------------------------------------------------


def views(loads, **kw):
    return [ReplicaView(f"r{i}", inflight=x, **kw) for i, x in enumerate(loads)]


def test_bounded_load_hash_equals_consistent_hash_when_unloaded():
    ch, bl = ConsistentHash(), BoundedLoadHash(epsilon=0.25)
    for k in range(200):
        req = RouteRequest(f"q{k}", prefix_key=f"prefix-{k}")
        assert ch.select(req, views([0] * 4), 0) == bl.select(req, views([0] * 4), 0)
    assert bl.spills == 0


def test_bounded_load_hash_spills_a_hot_prefix_to_the_next_ring_member():
    bl = BoundedLoadHash(epsilon=0.25)
    req = RouteRequest("q", prefix_key="hot")
    home = bl.select(req, views([0] * 4), 0)
    loads = [0] * 4
    loads[int(home[1:])] = 10                              # far above (1.25 * 11/4)
    spill = bl.select(req, views(loads), 0)
    assert spill != home and bl.spills == 1
    # the spill is sticky: same overloaded state -> same second choice
    assert bl.select(req, views(loads), 0) == spill


def test_load_scored_prefers_reported_queue_over_router_inflight():
    pol = LoadScored()
    req = RouteRequest("q", prefix_key=None)
    # router thinks r0 is idle, but r0 reports a deep queue
    vs = [ReplicaView("r0", inflight=0, queue_depth=20),
          ReplicaView("r1", inflight=3, queue_depth=3)]
    assert pol.select(req, vs, 0) == "r1"
    assert pol.used_reported_load == 2


def test_load_scored_affinity_beats_small_load_gap():
    pol = LoadScored()
    req = RouteRequest("q", prefix_key="p")
    pol.on_assign(req, "r1", 0)
    vs = [ReplicaView("r0", queue_depth=1), ReplicaView("r1", queue_depth=4)]
    assert pol.select(req, vs, 1) == "r1"


def test_new_policies_registered():
    assert isinstance(build_policy("bounded_load_hash", epsilon=0.5), BoundedLoadHash)
    assert isinstance(build_policy("load_scored", w_prefix=1.0), LoadScored)


# -- session affinity through the router ---------------------------------------


def test_router_routes_a_session_to_one_replica_and_forwards_session_fields():
    import asyncio

    import httpx

    from serving.router.app import create_router_app

    seen: list[tuple[str, dict]] = []

    class Client:
        async def probe(self, target, timeout_s):
            return True

        async def complete_chat(self, target, payload, timeout_s):
            seen.append((target.replica_id, payload))
            return {"choices": [{"message": {"content": "x"}}]}

        async def stream_chat(self, target, payload, timeout_s):  # pragma: no cover
            yield "data: [DONE]\n\n"

    targets = [ReplicaTarget(f"r{i}", f"http://r{i}") for i in range(4)]
    app = create_router_app(targets, policy=BoundedLoadHash(), client=Client())

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://router") as c:
            for turn in range(6):
                for sess in ("alpha", "beta", "gamma"):
                    body = {"messages": [{"role": "user", "content": f"turn {turn} {sess}"}],
                            "session_id": sess, "session_returns": True, "tool": "grep"}
                    r = await c.post("/v1/chat/completions", json=body)
                    assert r.status_code == 200

    asyncio.run(go())
    by_session: dict[str, set[str]] = {}
    for rid, payload in seen:
        assert payload["session_returns"] is True and payload["tool"] == "grep"
        by_session.setdefault(payload["session_id"], set()).add(rid)
    assert all(len(v) == 1 for v in by_session.values()), by_session
