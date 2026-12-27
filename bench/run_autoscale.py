"""
Phase 2 autoscaling comparison: one time-varying load profile, one fleet router,
one autoscaler arm per run.

The profile is a compressed day: quiet, a ramp, a plateau, quiet, a sudden spike,
quiet. A spike is where autoscalers differ most: a signal that reacts late
spends the spike's first minute below capacity, and every request in that minute
misses its TTFT SLO. A signal that over-reacts holds replicas through the quiet
that follows. So both numbers are reported for every arm:

- SLO attainment over the whole profile, and inside the spike alone;
- GPU-seconds: the integral of replicas over time, counting STARTING replicas
  (they are already paid for) and stopping ones until they exit;
- cost per 1M output tokens at a stated $/GPU-hour (the rate is nominal; the
  number is for comparing arms in the unit inference companies use).

    python -m bench.run_autoscale --url http://127.0.0.1:8600 --label queue \\
        --out results/p2_fleet/autoscale/H200 --gpu-dollars-per-hour 3.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

import httpx

# (seconds, start rps, end rps): linear within each segment.
PROFILE = [
    (60, 1.0, 1.0),
    (60, 1.0, 12.0),     # ramp
    (120, 12.0, 12.0),   # plateau
    (90, 2.0, 2.0),      # quiet
    (60, 20.0, 20.0),    # SPIKE: a step, not a ramp
    (120, 1.0, 1.0),     # quiet again: does the fleet come back down?
]
SPIKE = (390.0, 450.0)
SYSTEM = [f"You are a support agent for product {i}. " * 60 for i in range(4)]


def rate_at(t: float, scale: float) -> float:
    acc = 0.0
    for dur, a, b in PROFILE:
        if t < acc + dur:
            return scale * (a + (b - a) * (t - acc) / dur)
        acc += dur
    return 0.0


def arrivals(scale: float, seed: int) -> list[float]:
    """Non-homogeneous Poisson by thinning."""
    rng = random.Random(seed)
    total = sum(d for d, _, _ in PROFILE)
    peak = scale * max(max(a, b) for _, a, b in PROFILE)
    t, out = 0.0, []
    while True:
        t += rng.expovariate(peak)
        if t >= total:
            return out
        if rng.random() < rate_at(t, scale) / peak:
            out.append(t)


async def one(client, url, i, t_sched, t0, args, out):
    rng = random.Random(i)
    body = {"messages": [{"role": "system", "content": SYSTEM[i % 4]},
                         {"role": "user",
                          "content": f"ticket {i}: " + "word " * rng.randint(50, 300)}],
            "max_tokens": args.output_tokens, "ignore_eos": True, "stream": True}
    sent = time.monotonic()
    ttft = None
    n = 0
    ok = False
    try:
        async with client.stream("POST", url, json=body, timeout=args.timeout) as r:
            if r.status_code == 200:
                async for line in r.aiter_lines():
                    if line.startswith("data:") and '"content"' in line:
                        if ttft is None:
                            ttft = time.monotonic() - sent
                        n += 1
                    if line.strip() == "data: [DONE]":
                        ok = True
            status = r.status_code
    except Exception as exc:  # noqa: BLE001
        status = type(exc).__name__
    out.append({"i": i, "t": t_sched, "ttft_ms": None if ttft is None else ttft * 1e3,
                "tokens": n, "ok": ok, "status": status})


async def main_async(args):
    global PROFILE, SPIKE
    if args.time_scale != 1.0:
        PROFILE = [(d * args.time_scale, a, b) for d, a, b in PROFILE]
        SPIKE = (SPIKE[0] * args.time_scale, SPIKE[1] * args.time_scale)
    base = args.url.rstrip("/")
    times = arrivals(args.scale, args.seed)
    results: list[dict] = []
    timeline: list[dict] = []
    stop = asyncio.Event()

    async def watch(t0):
        async with httpx.AsyncClient() as c:
            while not stop.is_set():
                try:
                    f = (await c.get(f"{base}/fleet", timeout=5)).json()
                    states = [r["state"] for r in f["replicas"]]
                    timeline.append({"t": time.monotonic() - t0,
                                     "replicas": len(states) + len(f.get("draining", [])),
                                     "ready": states.count("ready")})
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(1.0)

    t0 = time.monotonic()
    w = asyncio.create_task(watch(t0))
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=None)) as client:
        tasks = []
        for i, ts in enumerate(times):
            delay = t0 + ts - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(
                one(client, f"{base}/v1/chat/completions", i, ts, t0, args, results)))
        await asyncio.gather(*tasks)
    await asyncio.sleep(args.tail)
    stop.set()
    await w
    async with httpx.AsyncClient() as c:
        fleet = (await c.get(f"{base}/fleet")).json()

    def attain(rows):
        good = [r for r in rows if r["ok"] and r["ttft_ms"] is not None
                and r["ttft_ms"] <= args.slo_ttft_ms]
        return len(good) / len(rows) if rows else None

    gpu_s = 0.0
    for a, b in zip(timeline, timeline[1:], strict=False):
        gpu_s += a["replicas"] * (b["t"] - a["t"])
    out_tokens = sum(r["tokens"] for r in results)
    ttfts = sorted(r["ttft_ms"] for r in results if r["ttft_ms"] is not None)
    spike = [r for r in results if SPIKE[0] <= r["t"] < SPIKE[1]]
    res = {
        "label": args.label, "scale": args.scale, "requests": len(results),
        "failed": sum(not r["ok"] for r in results),
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_attainment": attain(results), "slo_attainment_spike": attain(spike),
        "ttft_p50_ms": ttfts[len(ttfts) // 2] if ttfts else None,
        "ttft_p99_ms": (ttfts[min(len(ttfts) - 1, math.ceil(0.99 * len(ttfts)) - 1)]
                        if ttfts else None),
        "gpu_seconds": gpu_s,
        "output_tokens": out_tokens,
        "gpu_dollars_per_hour": args.gpu_dollars_per_hour,
        "dollars_per_million_output_tokens": (gpu_s / 3600 * args.gpu_dollars_per_hour
                                              / max(1, out_tokens) * 1e6),
        "max_replicas": max((p["replicas"] for p in timeline), default=0),
        "cold_starts_s": [e["detail"] for e in fleet.get("event_log", []) if e["kind"] == "ready"],
        "events": fleet.get("event_log", []),
        "autoscaler": fleet.get("autoscaler"),
        "cut_by_drain_timeout": fleet.get("cut_by_drain_timeout"),
        "timeline": timeline,
        "requests_detail": results,
        "profile": PROFILE, "spike_window_s": SPIKE,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"autoscale_{args.label}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("label", "requests", "failed", "slo_attainment",
                                          "slo_attainment_spike", "ttft_p99_ms", "gpu_seconds",
                                          "dollars_per_million_output_tokens", "max_replicas",
                                          "cut_by_drain_timeout")}), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--scale", type=float, default=1.0, help="multiplies every rate in PROFILE")
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--slo-ttft-ms", type=float, default=1000)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--tail", type=float, default=30,
                   help="seconds to keep watching after the last arrival")
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="compress the profile in time (0.1 = 10x shorter); for smoke tests")
    p.add_argument("--gpu-dollars-per-hour", type=float, default=3.5)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--out", required=True)
    asyncio.run(main_async(p.parse_args(argv)))


if __name__ == "__main__":
    main()
