"""
Fleet mechanics check on CPU: fleet router + ProcessOrchestrator + mock replicas.

Starts the router (which starts FLEET_MIN mock replicas), sends a burst of
streaming requests well above one replica's capacity, then goes quiet. Records:
scale-up events and cold starts, scale-down drains, and whether any client
stream was cut. A mechanics check only: mock replicas produce no performance
numbers.

    python scripts/fleet_smoke.py --out results/p2_fleet/smoke_cpu.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


async def one(client, url, i, out):
    body = {"messages": [{"role": "system", "content": f"group{i % 6}-" * 400},
                         {"role": "user", "content": f"question {i}"}],
            "max_tokens": 64, "stream": True}
    t0 = time.monotonic()
    n, ok = 0, False
    try:
        async with client.stream("POST", url, json=body, timeout=120) as r:
            async for line in r.aiter_lines():
                if line.startswith("data:") and '"content"' in line:
                    n += 1
                if line.strip() == "data: [DONE]":
                    ok = True
            status = r.status_code
    except Exception as exc:  # noqa: BLE001
        status = repr(exc)
    out.append({"i": i, "status": status, "tokens": n, "complete": ok,
                "e2e_s": time.monotonic() - t0})


async def drive(base, rps, seconds):
    out: list[dict] = []
    async with httpx.AsyncClient() as client:
        tasks = []
        for i in range(int(rps * seconds)):
            tasks.append(asyncio.create_task(one(client, f"{base}/v1/chat/completions", i, out)))
            await asyncio.sleep(1 / rps)
        await asyncio.gather(*tasks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=9310)
    ap.add_argument("--rps", type=float, default=40)
    ap.add_argument("--burst-s", type=float, default=40)
    ap.add_argument("--quiet-s", type=float, default=50)
    args = ap.parse_args()
    env = {**os.environ,
           "ROUTER_POLICY": "load_scored",
           "FLEET_ORCHESTRATOR": "process",
           "FLEET_COMMAND": f"{sys.executable} -m serving.fleet.mock_replica --port {{port}}",
           "FLEET_SLOTS": "0,0,0,0", "FLEET_BASE_PORT": "9320",
           "FLEET_SIGNAL": "queue", "FLEET_TARGET": "2", "FLEET_MIN": "1", "FLEET_MAX": "4",
           "FLEET_UP_COOLDOWN_S": "5", "FLEET_DOWN_COOLDOWN_S": "10",
           "FLEET_DOWN_WINDOW_S": "15", "FLEET_TICK_S": "0.5",
           "FLEET_LOG_DIR": str(ROOT / "logs/fleet_smoke"),
           # Slow mock replica: ~8 concurrent streams saturate one.
           "MOCK_BASE_MS": "20", "MOCK_PER_SEQ_MS": "2", "MOCK_MAX_BATCH": "8",
           "MOCK_PREFILL_MS_PER_TOKEN": "0.05", "MOCK_KV_TOKENS": "20000",
           "PYTHONPATH": str(ROOT)}
    router = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.fleet.app:build_fleet_router", "--factory",
         "--port", str(args.port), "--log-level", "warning"], env=env, cwd=ROOT)
    base = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(100):
            try:
                reps = httpx.get(f"{base}/fleet").json()["replicas"]
                if any(r["state"] == "ready" for r in reps):
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)
        time.sleep(2)
        t0 = time.monotonic()
        timeline = []

        async def watch(stop):
            async with httpx.AsyncClient() as c:
                while not stop.is_set():
                    f = (await c.get(f"{base}/fleet")).json()
                    timeline.append({"t": round(time.monotonic() - t0, 1),
                                     "replicas": len(f["replicas"]),
                                     "ready": sum(r["state"] == "ready" for r in f["replicas"]),
                                     "draining": len(f["draining"])})
                    await asyncio.sleep(1)

        async def run():
            stop = asyncio.Event()
            w = asyncio.create_task(watch(stop))
            reqs = await drive(base, args.rps, args.burst_s)
            await asyncio.sleep(args.quiet_s)
            stop.set()
            await w
            return reqs

        reqs = asyncio.run(run())
        fleet = httpx.get(f"{base}/fleet").json()
        router_health = httpx.get(f"{base}/health").json()
    finally:
        router.terminate()
        router.wait(30)
    complete = sum(r["complete"] for r in reqs)
    res = {
        "what": "fleet mechanics on CPU with mock replicas; NOT performance data",
        "requests": len(reqs), "complete": complete,
        "incomplete": [r for r in reqs if not r["complete"]][:20],
        "max_replicas_seen": max(p["replicas"] for p in timeline),
        "final_replicas": timeline[-1]["replicas"],
        "timeline": timeline,
        "fleet_events": fleet["event_log"],
        "cut_by_drain_timeout": fleet["cut_by_drain_timeout"],
        "router_metrics": router_health.get("metrics", router_health),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("timeline", "fleet_events",
                                                                 "router_metrics")}, indent=1))
    print("timeline:", [(p["t"], p["replicas"], p["ready"], p["draining"]) for p in timeline])
    for e in fleet["event_log"]:
        print(" ", round(e["at"] % 1000, 1), e["kind"], e["replica_id"], e["detail"])


if __name__ == "__main__":
    main()
