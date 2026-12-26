"""
M4 criterion: text-only throughput is within 2% of the code before the VLM work.

Starts the HTTP server from two source trees in turn (the pre-VLM commit and
this one), on the same text-only checkpoint and the same GPU, and drives each
with the same closed-loop load: `--concurrency` clients, each sending the next
prompt as soon as its previous answer is back, until `--requests` are done.
Throughput is completion tokens (from the server's own `usage`) per second of
wall time. The trees alternate (old, new, old, new, ...) so that drift on a
shared node hits both equally; the verdict compares medians.

Uses only what both trees have: `/health` and non-streaming
`/v1/chat/completions` with `usage`.

    python scripts/vlm/text_throughput.py --old /path/to/pre_vlm_tree \
        --weights $STORE/models/Llama-3.2-3B-Instruct --out results/vlm/m4/<GPU>
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FACTORY = "serving.server.app:build_default_app"
TOPICS = ["rivers", "bridges", "bread", "volcanoes", "chess", "bees", "glaciers", "violins",
          "tides", "maps", "clocks", "forests", "salt", "telescopes", "wool", "railways"]


def prompts(n: int) -> list[str]:
    return [f"Write a detailed paragraph about {TOPICS[i % len(TOPICS)]}, "
            f"numbered note {i}, and keep going until you are told to stop." for i in range(n)]


def start(tree: Path, weights: str, port: int, log_path: Path, timeout: float):
    import httpx

    env = dict(os.environ)
    env.update({
        "LLM_WEIGHTS_PATH": weights, "HF_HUB_OFFLINE": "1", "SERVING_MODEL_ID": "bench",
        "SERVING_PREFIX_CACHE": "0",
        "PYTHONPATH": os.pathsep.join([str(tree), str(tree / "vendor" / "llm_inference_engine")]),
    })
    log = log_path.open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", FACTORY, "--factory", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server from {tree} exited {proc.returncode}; see {log_path}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    stop(proc)
    raise RuntimeError(f"server from {tree} not healthy after {timeout}s; see {log_path}")


def stop(proc) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=60)


def drive(port: int, n_requests: int, concurrency: int, max_tokens: int) -> dict:
    import httpx

    work = prompts(n_requests)
    lock = threading.Lock()
    nxt = [0]
    tokens: list[int] = []
    prompt_tokens: list[int] = []
    errors: list[str] = []

    def worker():
        with httpx.Client(timeout=300.0) as client:
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= len(work):
                    return
                try:
                    r = client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
                        "model": "bench", "max_tokens": max_tokens, "temperature": 0.0,
                        "messages": [{"role": "user", "content": work[i]}]})
                    r.raise_for_status()
                    u = r.json()["usage"]
                    with lock:
                        tokens.append(int(u["completion_tokens"]))
                        prompt_tokens.append(int(u["prompt_tokens"]))
                except Exception as e:                       # recorded, and fails the run
                    with lock:
                        errors.append(f"{i}: {e!r}"[:300])

    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return {"requests": len(tokens), "errors": errors, "completion_tokens": sum(tokens),
            "prompt_tokens": sum(prompt_tokens), "wall_s": wall,
            "tokens_per_s": sum(tokens) / wall, "requests_per_s": len(tokens) / wall}


def sha(tree: Path) -> str:
    return subprocess.run(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--old", required=True, type=Path, help="checkout of the pre-VLM commit")
    ap.add_argument("--new", type=Path, default=ROOT)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--port", type=int, default=8078)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--requests", type=int, default=192)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--warmup-requests", type=int, default=32)
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    trees = {"old": args.old.resolve(), "new": args.new.resolve()}
    runs: list[dict] = []
    for rnd in range(args.rounds):
        for name, tree in trees.items():
            log_path = args.out / f"text_throughput_server_{name}_{rnd}.log"
            proc = start(tree, args.weights, args.port, log_path, args.startup_timeout)
            try:
                drive(args.port, args.warmup_requests, args.concurrency, args.max_tokens)
                res = drive(args.port, args.requests, args.concurrency, args.max_tokens)
            finally:
                stop(proc)
            res.update({"tree": name, "round": rnd})
            runs.append(res)
            print(f"round {rnd} {name}: {res['tokens_per_s']:.1f} tok/s, "
                  f"{res['requests']} requests, {res['completion_tokens']} tokens in "
                  f"{res['wall_s']:.1f} s, errors {len(res['errors'])}", flush=True)

    med = {n: statistics.median(r["tokens_per_s"] for r in runs if r["tree"] == n) for n in trees}
    spread = {n: (min(r["tokens_per_s"] for r in runs if r["tree"] == n),
                  max(r["tokens_per_s"] for r in runs if r["tree"] == n)) for n in trees}
    ratio = med["new"] / med["old"]
    clean = all(not r["errors"] and r["requests"] == args.requests for r in runs)
    same_work = len({(r["completion_tokens"], r["prompt_tokens"]) for r in runs}) == 1
    passed = clean and ratio >= 1.0 - args.tolerance
    out = {"weights": Path(args.weights).name, "sha": {n: sha(t) for n, t in trees.items()},
           "settings": {k: getattr(args, k) for k in
                        ("rounds", "requests", "concurrency", "max_tokens", "warmup_requests",
                         "tolerance")},
           "runs": runs, "median_tokens_per_s": med, "min_max_tokens_per_s": spread,
           "new_over_old": ratio, "all_runs_clean": clean, "same_token_counts_every_run": same_work,
           "pass": passed}
    (args.out / "text_throughput.json").write_text(json.dumps(out, indent=2))
    print(f"\nmedian tok/s old {med['old']:.1f} (range {spread['old'][0]:.1f}-{spread['old'][1]:.1f})"
          f"  new {med['new']:.1f} (range {spread['new'][0]:.1f}-{spread['new'][1]:.1f})"
          f"  new/old {ratio:.4f}  same token counts every run: {same_work}")
    print("TEXT THROUGHPUT " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
