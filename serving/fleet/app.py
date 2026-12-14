"""
A router that owns its fleet: `uvicorn serving.fleet.app:build_fleet_router --factory`.

Configured by environment, because Slurm and Kubernetes launch it, not Python.

    ROUTER_POLICY        a name from serving.router.policy.POLICIES (required)
    FLEET_ORCHESTRATOR   process | kubernetes
    FLEET_COMMAND        process only: replica command, with {port} and {replica_id}
    FLEET_SLOTS          process only: comma-separated CUDA_VISIBLE_DEVICES values,
                         one per replica that may run ("0,1,2,3" or "0,0,0,0")
    FLEET_BASE_PORT      process only (default 8100)
    FLEET_K8S_*          kubernetes only, see serving/fleet/k8s_orch.py
    FLEET_INITIAL        replicas to start at boot (default FLEET_MIN)
    FLEET_SIGNAL         queue | kv | rate | static
    FLEET_TARGET         per-replica target for the signal
    FLEET_MIN / FLEET_MAX
    FLEET_UP_COOLDOWN_S / FLEET_DOWN_COOLDOWN_S / FLEET_DOWN_WINDOW_S
    FLEET_TICK_S         controller period (default 1.0)
    FLEET_PROBE_S        router probe period, which is also the load-report period (default 0.25)

GET /fleet returns the controller snapshot and its event log, which is how a
benchmark records when each replica started, became ready and was drained.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncGenerator

from fastapi import FastAPI

from serving.fleet.autoscaler import Autoscaler, AutoscalerConfig
from serving.fleet.controller import FleetController, run_controller
from serving.router.app import RouterConfig, create_router_app
from serving.router.health import HealthConfig, ReplicaPool
from serving.router.policy import PrefixKeyer, build_policy


def _f(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def build_orchestrator():
    kind = os.environ.get("FLEET_ORCHESTRATOR", "process")
    if kind == "process":
        from serving.fleet.orchestrator import ProcessOrchestrator

        return ProcessOrchestrator(
            os.environ["FLEET_COMMAND"],
            [s for s in os.environ["FLEET_SLOTS"].split(",") if s],
            base_port=int(_f("FLEET_BASE_PORT", 8100)),
            log_dir=os.environ.get("FLEET_LOG_DIR", "logs/fleet"),
        )
    if kind == "kubernetes":
        from serving.fleet.k8s_orch import KubernetesOrchestrator

        return KubernetesOrchestrator.from_env()
    raise SystemExit(f"FLEET_ORCHESTRATOR must be process or kubernetes, got {kind!r}")


def build_fleet_router(orchestrator=None) -> FastAPI:
    policy_name = os.environ["ROUTER_POLICY"]
    cfg = AutoscalerConfig(
        signal=os.environ.get("FLEET_SIGNAL", "queue"),  # type: ignore[arg-type]
        target=_f("FLEET_TARGET", 4.0),
        min_replicas=int(_f("FLEET_MIN", 1)),
        max_replicas=int(_f("FLEET_MAX", 4)),
        up_cooldown_s=_f("FLEET_UP_COOLDOWN_S", 15.0),
        down_cooldown_s=_f("FLEET_DOWN_COOLDOWN_S", 60.0),
        down_window_s=_f("FLEET_DOWN_WINDOW_S", 120.0),
        shed_weight_s=_f("FLEET_SHED_WEIGHT_S", 1.0),
    )
    orch = orchestrator or build_orchestrator()
    health = HealthConfig(probe_interval_s=_f("FLEET_PROBE_S", 0.25))
    pool = ReplicaPool([], health)
    keyer = PrefixKeyer()
    kwargs = {"keyer": keyer} if policy_name == "prefix_aware" else {}
    policy = build_policy(policy_name, **kwargs)
    app = create_router_app([], policy=policy, health=health, pool=pool,
                            config=RouterConfig(keyer=keyer))
    ctl = FleetController(pool, orch, Autoscaler(cfg))
    app.state.fleet = ctl

    initial = int(_f("FLEET_INITIAL", cfg.min_replicas))
    for _ in range(initial):
        orch.start()

    inner = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(a: FastAPI) -> AsyncGenerator[None, None]:
        task = asyncio.create_task(run_controller(
            ctl, _f("FLEET_TICK_S", 1.0), received=lambda: a.state.metrics.received,
            rejected=lambda: (a.state.metrics.shed_429 + a.state.metrics.unavailable_503
                              + a.state.metrics.failed)))
        async with inner(a):
            try:
                yield
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                if hasattr(orch, "shutdown"):
                    await asyncio.to_thread(orch.shutdown)

    app.router.lifespan_context = lifespan

    @app.get("/fleet")
    async def fleet() -> dict:
        return {
            **ctl.snapshot(),
            "policy": policy.stats(),
            "event_log": [e.__dict__ for e in ctl.events],
            "decisions": [d.__dict__ for d in ctl.autoscaler.decisions[-500:]],
        }

    return app
