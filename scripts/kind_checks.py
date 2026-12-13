"""
Fleet mechanics on Kubernetes (kind), with CPU mock replicas. NOT performance data.

Runs against the cluster from scripts/kind_up.sh. The fleet router in the
cluster uses KubernetesOrchestrator, so the autoscaler's decisions change the
`mock-replica` Deployment. Four checks:

  (a) scale_up    a load burst raises .spec.replicas; new pods are discovered
                  and admitted to the router pool (a "ready" event in GET /fleet)
  (b) scale_down  after the burst, replicas drain and are removed; zero client
                  streams cut; the pods Kubernetes deleted are exactly the pods
                  the controller drained (the pod-deletion-cost annotation)
  (c) pod_kill    a pod is force-deleted mid-load; the router notices it is
                  gone, the replacement is admitted, traffic continues. Failed
                  requests are counted and reported, whatever the number.
  (d) same_code   the decisions came from serving/fleet/autoscaler.py, and the
                  file inside the router pod is byte-identical to this checkout's

    python scripts/kind_checks.py --out results/p2_fleet/kind_checks.json
    python scripts/kind_checks.py --port-forward ...   # if the NodePort is unreachable
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
NS = "llm-fleet"
DEPLOY = "mock-replica"
SELECTOR = "app=mock-replica"


def kubectl(*args: str, timeout: float = 30) -> str:
    p = subprocess.run(["kubectl", "-n", NS, *args], capture_output=True, text=True,
                       timeout=timeout, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def cluster_view() -> dict:
    dep = json.loads(kubectl("get", "deployment", DEPLOY, "-o", "json"))
    pods = json.loads(kubectl("get", "pods", "-l", SELECTOR, "-o", "json"))["items"]
    return {
        "spec_replicas": dep["spec"].get("replicas", 0),
        "ready_replicas": dep["status"].get("readyReplicas", 0),
        "pods": {p["metadata"]["name"]: {
            "phase": p["status"].get("phase"),
            "deleting": bool(p["metadata"].get("deletionTimestamp")),
            "cost": (p["metadata"].get("annotations") or {}).get(
                "controller.kubernetes.io/pod-deletion-cost"),
        } for p in pods},
    }


# -- load ------------------------------------------------------------------------


async def one(client, url, i, out, t0):
    body = {"messages": [{"role": "system", "content": f"group{i % 6}-" * 400},
                         {"role": "user", "content": f"question {i}"}],
            "max_tokens": 64, "stream": True}
    start = time.monotonic() - t0
    n, ok, err = 0, False, None
    status = None
    try:
        async with client.stream("POST", url, json=body, timeout=180) as r:
            status = r.status_code
            async for line in r.aiter_lines():
                if line.startswith("data:") and '"content"' in line:
                    n += 1
                elif line.startswith("event: error"):
                    err = "router error event"
                if line.strip() == "data: [DONE]":
                    ok = True
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)
    out.append({"i": i, "status": status, "tokens": n, "complete": ok, "error": err,
                "start_s": round(start, 2), "end_s": round(time.monotonic() - t0, 2)})


async def drive(base, rps, seconds, t0, out):
    limits = httpx.Limits(max_connections=2000, max_keepalive_connections=200)
    async with httpx.AsyncClient(limits=limits) as client:
        tasks = []
        for i in range(int(rps * seconds)):
            tasks.append(asyncio.create_task(
                one(client, f"{base}/v1/chat/completions", i, out, t0)))
            await asyncio.sleep(1 / rps)
        await asyncio.gather(*tasks)


class Watcher:
    """Samples GET /fleet and the cluster once a second; keeps every decision."""

    def __init__(self, base: str, t0: float):
        self.base, self.t0 = base, t0
        self.timeline: list[dict] = []
        self.decisions: dict[float, dict] = {}
        self.pods_seen: dict[str, dict] = {}
        self.last_fleet: dict = {}

    async def sample(self, c: httpx.AsyncClient) -> None:
        f = (await c.get(f"{self.base}/fleet")).json()
        self.last_fleet = f
        for d in f["decisions"]:
            self.decisions[d["now"]] = d
        try:
            k = await asyncio.to_thread(cluster_view)
        except Exception as exc:  # noqa: BLE001
            k = {"error": repr(exc), "pods": {}}
        t = round(time.monotonic() - self.t0, 1)
        for name, p in k["pods"].items():
            rec = self.pods_seen.setdefault(name, {"first_seen_s": t, "gone_s": None,
                                                   "cost": None})
            rec["cost"] = p["cost"] or rec["cost"]
            rec["gone_s"] = None
        for name, rec in self.pods_seen.items():
            if name not in k["pods"] and rec["gone_s"] is None:
                rec["gone_s"] = t
        self.timeline.append({
            "t": t,
            "router_replicas": len(f["replicas"]),
            "router_ready": sum(r["state"] == "ready" for r in f["replicas"]),
            "draining": len(f["draining"]),
            "spec_replicas": k.get("spec_replicas"),
            "k8s_ready": k.get("ready_replicas"),
            "pods": len(k["pods"]),
        })

    async def run(self, stop: asyncio.Event) -> None:
        async with httpx.AsyncClient(timeout=10) as c:
            while not stop.is_set():
                try:
                    await self.sample(c)
                except Exception as exc:  # noqa: BLE001
                    self.timeline.append({"t": round(time.monotonic() - self.t0, 1),
                                          "error": repr(exc)})
                await asyncio.sleep(1)


async def wait_for(pred, timeout_s, every=1.0):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(every)
    return pred()


def summarize_requests(reqs: list[dict]) -> dict:
    """`shed`: refused up front with 429/503 by the router's backpressure (never
    started, safe to resend). `cut`: accepted, then broken or errored mid-way."""
    bad = [r for r in reqs if not r["complete"]]
    shed = [r for r in bad if r["status"] in (429, 503) and r["tokens"] == 0]
    cut = [r for r in bad if r not in shed]
    return {"sent": len(reqs), "complete": len(reqs) - len(bad), "incomplete": len(bad),
            "shed_429_503": len(shed), "cut": len(cut),
            "cut_after_tokens": sum(1 for r in cut if r["tokens"] > 0),
            "incomplete_examples": (cut + shed)[:10]}


NODE = "llm-fleet-control-plane"


def node_sh(cmd: str, timeout: float = 10) -> subprocess.CompletedProcess:
    """Run a shell command on the kind node container (crictl, curl live there)."""
    return subprocess.run(["docker", "exec", NODE, "sh", "-c", cmd], capture_output=True,
                          text=True, timeout=timeout, check=False)


async def answers_until_gone(ip: str, t_kill: float, limit_s: float = 60) -> float | None:
    """Seconds after the kill that the victim's process still answered /health."""
    last = None
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        p = await asyncio.to_thread(
            node_sh, f"curl -fsS -m 1 -o /dev/null http://{ip}:8000/health")
        if p.returncode != 0:
            return last
        last = round(time.monotonic() - t_kill, 1)
        await asyncio.sleep(0.25)
    return last


def sigkill_replica(pod: str) -> str:
    """SIGKILL the replica's main process from the node: a crash, no preStop, no SIGTERM."""
    st = json.loads(kubectl("get", "pod", pod, "-o", "json"))["status"]
    cid = st["containerStatuses"][0]["containerID"].split("://", 1)[1]
    p = node_sh(f"kill -9 $(crictl inspect --output go-template --template "
                f"'{{{{.info.pid}}}}' {cid})")
    if p.returncode != 0:
        raise RuntimeError(f"sigkill failed: {p.stderr}")
    return cid


async def kill_phase(base, w, args, t0, at_min, how: str) -> dict:
    """
    force_delete  `kubectl delete pod --grace-period=0 --force`: what the brief
                  asks for. The API object goes at once; the kubelet still stops
                  the container itself, so we measure how long it kept answering.
    sigkill       kill -9 of the replica process: a real crash. The pod stays
                  (restartPolicy Always), goes not-Ready, and its container restarts.
    """
    tag = "c" if how == "force_delete" else "c2"
    print(f"[{tag}] steady {args.kill_rps} rps x {args.kill_load_s}s, {how} at "
          f"{args.kill_at_s}s ...", flush=True)
    n_events = len(w.last_fleet["event_log"])
    # Router clock at phase start: its pool keeps only the last 200 events, so
    # filter them by time rather than by position.
    router_t0 = w.last_fleet["decisions"][-1]["now"]
    steady: list[dict] = []
    start = time.monotonic() - t0
    load = asyncio.create_task(drive(base, args.kill_rps, args.kill_load_s, t0, steady))
    await asyncio.sleep(args.kill_at_s)
    ready = [r["id"] for r in w.last_fleet["replicas"] if r["state"] == "ready"]
    victim = random.Random(how).choice(sorted(ready))
    ip = json.loads(kubectl("get", "pod", victim, "-o", "json"))["status"]["podIP"]
    kill_t = time.monotonic() - t0
    t_kill_mono = time.monotonic()
    if how == "force_delete":
        kubectl("delete", "pod", victim, "--grace-period=0", "--force", "--wait=false")
    else:
        sigkill_replica(victim)
    survived = asyncio.create_task(answers_until_gone(ip, t_kill_mono))
    print(f"[{tag}] {how} {victim} at t={kill_t:.1f}s ({len(ready)} ready)", flush=True)
    await load
    survived_s = await survived
    await wait_for(at_min, args.settle_s)
    await asyncio.sleep(2)
    fleet = w.last_fleet
    ev = fleet["event_log"][n_events:]
    async with httpx.AsyncClient(timeout=10) as c:
        h1 = (await c.get(f"{base}/health")).json()["fleet"]
    pool_ev = [e for e in h1.get("events", [])
               if e.get("replica_id") == victim and e.get("at", 0) >= router_t0]
    lost = [e for e in ev if e["kind"] == "lost" and e["replica_id"] == victim]
    quarantined = [e for e in pool_ev if e.get("kind") == "quarantined"]
    detected = bool(lost or quarantined)
    req = summarize_requests(steady)
    open_at_kill = sum(1 for r in steady if r["start_s"] <= kill_t <= r["end_s"])
    after = [r for r in steady if r["start_s"] > kill_t + 1]
    replacement = sorted(n for n, r in w.pods_seen.items()
                         if r["first_seen_s"] >= kill_t and n != victim)
    res = {
        "pass": detected and bool(after) and all(r["complete"] for r in after),
        "how": how,
        "victim": victim,
        "killed_at_s_into_phase": round(kill_t - start, 1),
        "ready_replicas_at_kill": len(ready),
        "client_streams_open_at_kill": open_at_kill,
        "victim_answered_health_for_s_after_kill": survived_s,
        "router_detected": detected,
        "controller_lost_events": len(lost),
        "router_pool_events_for_victim": pool_ev[:10],
        "replacement_pods_seen": replacement,
        "admitted_after_kill": sorted({e["replica_id"] for e in ev if e["kind"] == "ready"}),
        "requests": req,
        "requests_started_after_kill_plus_1s": len(after),
        "of_which_complete": sum(r["complete"] for r in after),
        "failed_requests": req["incomplete"],
    }
    print(f"[{tag}] pass={res['pass']} failed={req['incomplete']}/{req['sent']} "
          f"(cut after tokens {req['cut_after_tokens']}) detected={detected} "
          f"victim answered /health {survived_s if survived_s is not None else 'never'}"
          f"{'s' if survived_s is not None else ''} after kill", flush=True)
    return res


# -- main ------------------------------------------------------------------------


async def run_checks(base: str, args) -> dict:
    t0 = time.monotonic()
    w = Watcher(base, t0)
    stop = asyncio.Event()
    async with httpx.AsyncClient(timeout=10) as c:
        await c.get(f"{base}/health")        # starts the router's prober (load reports)
        await w.sample(c)
    # The router outlives a run; keep only decisions made during this one.
    router_start = max(w.decisions, default=0.0)
    w.decisions.clear()
    watch = asyncio.create_task(w.run(stop))

    def at_min() -> bool:
        tl = [p for p in w.timeline if "spec_replicas" in p]
        return bool(tl) and tl[-1]["spec_replicas"] == 1 and tl[-1]["router_ready"] == 1 \
            and tl[-1]["pods"] == 1

    if not await wait_for(at_min, 300):
        raise SystemExit(f"fleet did not settle at 1 replica: {w.timeline[-1]}")
    n_events0 = len(w.last_fleet["event_log"])
    pods_before = set(cluster_view()["pods"])

    # ---- (a) + (b): burst, then quiet until back at min ----------------------
    print(f"[a/b] burst {args.rps} rps x {args.burst_s}s ...", flush=True)
    burst: list[dict] = []
    ph1_start = time.monotonic() - t0
    await drive(base, args.rps, args.burst_s, t0, burst)
    print("[a/b] burst done; waiting for scale-down ...", flush=True)
    settled = await wait_for(at_min, args.settle_s)
    await asyncio.sleep(2)
    ph1_end = time.monotonic() - t0
    fleet1 = w.last_fleet
    ev1 = fleet1["event_log"][n_events0:]
    tl1 = [p for p in w.timeline if "spec_replicas" in p and ph1_start <= p["t"] <= ph1_end]

    started_pods = sorted(n for n, r in w.pods_seen.items()
                          if n not in pods_before and r["first_seen_s"] >= ph1_start)
    admitted = sorted({e["replica_id"] for e in ev1 if e["kind"] == "ready"})
    drained = sorted({e["replica_id"] for e in ev1 if e["kind"] == "drain"
                      and not e["replica_id"].startswith("pending-")})
    stopped = sorted({e["replica_id"] for e in ev1 if e["kind"] == "stopped"
                      and not e["replica_id"].startswith("pending-")})
    removed = sorted(n for n, r in w.pods_seen.items()
                     if r["gone_s"] is not None and ph1_start <= r["gone_s"] <= ph1_end)
    req1 = summarize_requests(burst)
    max_spec = max(p["spec_replicas"] for p in tl1)
    scale_up = {
        "pass": max_spec > 1 and bool(set(admitted) & set(started_pods)),
        "max_spec_replicas": max_spec,
        "max_router_ready": max(p["router_ready"] for p in tl1),
        "new_pods": started_pods,
        "admitted_by_router": admitted,
        "first_scale_up_s_after_burst_start": next(
            (round(p["t"] - ph1_start, 1) for p in tl1 if p["spec_replicas"] > 1), None),
        "start_events": [e for e in ev1 if e["kind"] in ("start", "ready")],
    }
    scale_down = {
        "pass": settled and req1["incomplete"] == 0
        and fleet1["cut_by_drain_timeout"] == 0
        and set(removed) == set(stopped) and set(removed) <= set(drained),
        "settled_at_min": settled,
        "requests": req1,
        "cut_by_drain_timeout": fleet1["cut_by_drain_timeout"],
        "drained_by_controller": drained,
        "stopped_by_controller": stopped,
        "deleted_by_kubernetes": removed,
        "deleted_exactly_the_drained_pods": set(removed) == set(stopped),
        "deletion_cost_seen": {n: w.pods_seen[n]["cost"] for n in removed},
        "drain_events": [e for e in ev1 if e["kind"] in ("drain", "stopped")],
    }
    print(f"[a] pass={scale_up['pass']} max_spec={max_spec} new={started_pods}", flush=True)
    print(f"[b] pass={scale_down['pass']} requests={req1['complete']}/{req1['sent']} "
          f"shed={req1['shed_429_503']} cut={req1['cut']} "
          f"removed={removed} stopped={stopped}", flush=True)

    # ---- (c): kill a replica mid-load, two ways -----------------------------------
    pod_kill = await kill_phase(base, w, args, t0, at_min, "force_delete")
    crash = await kill_phase(base, w, args, t0, at_min, "sigkill")
    fleet2 = w.last_fleet
    stop.set()
    await watch

    # ---- (d): same code ---------------------------------------------------------
    files = ["serving/fleet/autoscaler.py", "serving/fleet/controller.py",
             "serving/fleet/k8s_orch.py"]
    in_pod = json.loads(kubectl(
        "exec", "deploy/fleet-router", "--", "python", "-c",
        "import hashlib,json,sys;print(json.dumps({f:hashlib.sha256(open('/app/'+f,'rb')"
        ".read()).hexdigest() for f in sys.argv[1:]}))", *files))
    local = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    decs = sorted((d for d in w.decisions.values() if d["now"] > router_start),
                  key=lambda d: d["now"])
    changes = [d for d in decs if d["desired"] != d["current"]]
    same_code = {
        "pass": in_pod == local and any(d["reason"].startswith("up:") for d in changes)
        and any(d["reason"].startswith("down:") for d in changes),
        "files_identical_in_router_pod": in_pod == local,
        "sha256": local,
        "autoscaler_config": fleet2["autoscaler"],
        "decisions_recorded": len(decs),
        "scaling_decisions": changes,
    }
    print(f"[d] pass={same_code['pass']} identical={in_pod == local} "
          f"changes={[(d['current'], d['desired'], d['reason']) for d in changes]}",
          flush=True)

    return {
        "what": ("fleet mechanics on a local kind cluster with CPU mock replicas; "
                 "NOT performance data"),
        "setup": {
            "orchestrator": "KubernetesOrchestrator (kubectl from inside the router pod)",
            "policy": "load_scored", "signal": "queue", "target": 2, "min": 1, "max": 4,
            "mock": "20 ms base step, max batch 8 (one replica saturates at ~8 streams)",
            "burst": {"rps": args.rps, "seconds": args.burst_s},
            "kill_phase": {"rps": args.kill_rps, "seconds": args.kill_load_s,
                           "kill_at_s": args.kill_at_s},
            "kubernetes": kubectl("version", "-o", "json"),
        },
        "checks": {"scale_up": scale_up, "scale_down": scale_down, "pod_kill": pod_kill,
                   "process_crash": crash, "same_code": same_code},
        "keda": {
            "run": False,
            "why": ("Not run. The fleet router already owns mock-replica's "
                    ".spec.replicas; a KEDA ScaledObject on the same Deployment "
                    "would be a second controller writing the same field. A fair "
                    "KEDA arm also needs a metrics source (Prometheus or the "
                    "metrics-api scaler on the router), which this demo does not "
                    "deploy. The rate signal in serving/fleet/autoscaler.py is the "
                    "stand-in for KEDA's request-rate scaling."),
        },
        "timeline": w.timeline,
        "pods_seen": w.pods_seen,
        "router_health_metrics": None,
        "orchestrator_poll_errors_note": "see router event_log controller_error entries",
        "event_log": fleet2["event_log"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/p2_fleet/kind_checks.json"))
    ap.add_argument("--base", default="http://127.0.0.1:30900")
    ap.add_argument("--port-forward", action="store_true",
                    help="reach the router with kubectl port-forward instead of the NodePort")
    # 12 rps is ~3x one slow mock replica (~3.5 req/s) and within four. At 40 rps,
    # more than 4 replicas can serve, the router sheds with 429 once each replica
    # holds 64 in flight (max_inflight_per_replica): that is backpressure working,
    # but it is not what these checks are about.
    ap.add_argument("--rps", type=float, default=12)
    ap.add_argument("--burst-s", type=float, default=40)
    ap.add_argument("--settle-s", type=float, default=300)
    ap.add_argument("--kill-rps", type=float, default=12)
    ap.add_argument("--kill-load-s", type=float, default=50)
    ap.add_argument("--kill-at-s", type=float, default=25)
    args = ap.parse_args()

    pf = None
    base = args.base
    if args.port_forward:
        pf = subprocess.Popen(["kubectl", "-n", NS, "port-forward", "svc/fleet-router",
                               "19000:9000"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        base = "http://127.0.0.1:19000"
    try:
        for _ in range(60):
            try:
                if httpx.get(f"{base}/fleet", timeout=2).status_code == 200:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)
        else:
            sys.exit(f"router not reachable at {base}; run scripts/kind_up.sh")
        res = asyncio.run(run_checks(base, args))
        try:
            res["router_health_metrics"] = httpx.get(f"{base}/health", timeout=5).json() \
                .get("fleet")
        except Exception:  # noqa: BLE001
            pass
    finally:
        if pf is not None:
            pf.terminate()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print("\nsummary:")
    for name, c in res["checks"].items():
        print(f"  {name:13s} {'PASS' if c['pass'] else 'FAIL'}")
    print(f"  keda          not run ({res['keda']['why'][:60]}...)")
    print(f"wrote {out}")
    sys.exit(0 if all(c["pass"] for c in res["checks"].values()) else 1)


if __name__ == "__main__":
    main()
