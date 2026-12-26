"""
Gate G3: does the full HTTP server produce the same tokens for an image request
no matter how the scheduler happens to run it?

G2 checks the model arithmetic through `PagedSession`. This gate adds
everything a real request passes through on top of that: base64 image parts,
server-side preprocessing, the prompt builder, the encode stage, chunked
prefill, batching with other requests, both caches, and preemption.

WHAT IS RUN
-----------
The server is started once per configuration (a real `uvicorn` process, the
same factory the benchmarks launch) and is sent the 20 gate pairs as
`POST /v1/chat/completions` with the JPEG file as a data URL, greedy, 64 new
tokens, `return_token_ids` set so ids are compared, not text.

    baseline      whole-prompt prefill, one request at a time, both caches off
    chunk64       prefill chunk 64 tokens (a chunk boundary inside every image)
    chunk512      prefill chunk 512 tokens (the server default)
    batched       all 20 pairs and 10 text requests in flight together
    caches_on     prefix cache and image cache on; the 20 pairs sequentially,
                  again (warm), then all together
    lazy          caches on plus lazy mode (skip the encode when cached KV
                  covers the image); same three passes
    tile_cap      at most 4 tiles encoded per scheduler step, all together
    preempt       a KV pool too small for the concurrent load, so requests are
                  preempted and recomputed; the configuration only counts if
                  the server's own counter shows at least one preemption

PASS RULE
---------
  1. In every configuration and every pass, each pair's token ids equal the
     baseline's ids for that pair. Exact equality, no tolerance: none of these
     knobs changes the arithmetic of a request.
  2. The baseline equals gate G2's output for the same encoder position-id
     variant (`--g2 g2_gate.json`), pair by pair. This ties the HTTP path to
     the Hugging Face comparison G2 made. Skipped, and reported as skipped,
     when `--g2` is not given.
  3. The preempt configuration actually preempted.

The Hugging Face fp16 reference is also compared with the baseline and the
count is recorded, as context. It does not decide this gate: G2 does that.

    python scripts/vlm/g3_gate.py --weights W --images COCO_DIR \\
        --g2 results/vlm/m3/GPU/g2_gate.json \\
        --reference results/vlm/m0/GPU/reference_fp16.json \\
        --out results/vlm/m4/GPU

Exit status 0 means the gate passed.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path[:0] = [str(ROOT)]

MAX_NEW_TOKENS = 64
GIB = 1024 ** 3
FACTORY = "serving.server.app:build_default_app"
TEXT_PROMPTS = [
    "Name three colours.", "What is two plus two?", "Write one sentence about the sea.",
    "What is the capital of France?", "List two fruits.", "Say hello in Spanish.",
    "What day comes after Monday?", "Name a planet.", "What is water made of?",
    "Give one synonym for fast.",
]

COLD = {"SERVING_PREFIX_CACHE": "0", "SERVING_IMAGE_CACHE_BYTES": "0"}
WARM = {"SERVING_PREFIX_CACHE": "1", "SERVING_IMAGE_CACHE_BYTES": str(2 * GIB)}

# name -> (environment, passes). A pass is "seq" (one request at a time) or
# "all" (every request in flight together, text requests mixed in).
CONFIGS: dict[str, tuple[dict[str, str], tuple[str, ...]]] = {
    "baseline": ({**COLD, "SERVING_MAX_PREFILL_TOKENS": "8192"}, ("seq",)),
    "chunk64": ({**COLD, "SERVING_MAX_PREFILL_TOKENS": "64"}, ("seq",)),
    "chunk512": ({**COLD, "SERVING_MAX_PREFILL_TOKENS": "512"}, ("seq",)),
    "batched": ({**COLD, "SERVING_MAX_PREFILL_TOKENS": "512"}, ("all",)),
    "caches_on": ({**WARM, "SERVING_MAX_PREFILL_TOKENS": "512"}, ("seq", "seq", "all")),
    "lazy": ({**WARM, "SERVING_MAX_PREFILL_TOKENS": "512", "SERVING_IMAGE_CACHE_LAZY": "1"},
             ("seq", "seq", "all")),
    "tile_cap": ({**COLD, "SERVING_MAX_PREFILL_TOKENS": "512",
                  "SERVING_MAX_ENCODE_TILES_PER_STEP": "4"}, ("all",)),
}
PREEMPT_ENV = {**COLD, "SERVING_MAX_PREFILL_TOKENS": "512", "SERVING_PREEMPTION": "recompute"}


def provenance(args) -> dict:
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return None

    return {
        "git_sha": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_qos": os.environ.get("SLURM_JOB_QOS"),
        "node": platform.node(), "python": platform.python_version(),
        "weights": str(args.weights), "images": str(args.images),
        "g2": str(args.g2) if args.g2 else None,
        "reference": str(args.reference) if args.reference else None,
        "position_ids": args.position_ids,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #

def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def image_body(model: str, jpeg: bytes, question: str) -> dict:
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return {"model": model, "stream": False, "temperature": 0.0, "max_tokens": MAX_NEW_TOKENS,
            "return_token_ids": True,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": question}]}]}


def text_body(model: str, prompt: str) -> dict:
    return {"model": model, "stream": False, "temperature": 0.0, "max_tokens": 32,
            "return_token_ids": True, "messages": [{"role": "user", "content": prompt}]}


def compare(baseline: dict[str, list[int]], got: dict[str, list[int] | None]) -> dict:
    """Every request id in `baseline` against `got`. A missing answer is a mismatch."""
    rows = []
    for rid, want in baseline.items():
        ids = got.get(rid)
        div = first_divergence(want, ids) if ids is not None else 0
        if div is not None:
            rows.append({"request": rid, "first_divergence": div,
                         "missing": ids is None, "want": want, "got": ids})
    return {"requests": len(baseline), "identical": len(baseline) - len(rows),
            "pass": not rows, "mismatches": rows}


# --------------------------------------------------------------------------- #
# the server process
# --------------------------------------------------------------------------- #

class Server:
    def __init__(self, args, name: str, env: dict[str, str]):
        self.args, self.name = args, name
        self.base = f"http://127.0.0.1:{args.port}"
        self.log_path = Path(args.out) / f"g3_server_{name}.log"
        full = dict(os.environ)
        full.update({
            "LLM_WEIGHTS_PATH": str(args.weights), "HF_HUB_OFFLINE": "1",
            "SERVING_MODEL_ID": args.model, "SERVING_REQUIRE_VISION": "1",
            "SERVING_VISION_POSITION_IDS": args.position_ids,
            "PYTHONPATH": os.pathsep.join(p for p in [
                str(ROOT), str(ROOT / "vendor" / "llm_inference_engine"),
                os.environ.get("PYTHONPATH", "")] if p),
        })
        full.update(env)
        self.env_set = dict(env)
        self.env = full
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Server:
        import httpx

        self.log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", FACTORY, "--factory", "--host", "127.0.0.1",
             "--port", str(self.args.port), "--log-level", "warning"],
            cwd=ROOT, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
            start_new_session=True)
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server '{self.name}' exited with {self.proc.returncode} "
                                   f"during startup; see {self.log_path}")
            try:
                if httpx.get(self.base + "/health", timeout=2.0).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        self.__exit__(None, None, None)
        raise RuntimeError(f"server '{self.name}' not healthy after "
                           f"{self.args.startup_timeout}s; see {self.log_path}")

    def __exit__(self, *exc) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.log.close()

    def metrics(self) -> dict:
        import httpx

        return httpx.get(self.base + "/metrics", timeout=10.0).json()

    def run_pass(self, bodies: dict[str, dict], mode: str) -> dict[str, list[int] | None]:
        """Send every body. Returns request id -> token ids (None on any error)."""
        import httpx

        errors: dict[str, str] = {}

        async def one(client, rid, body):
            try:
                r = await client.post("/v1/chat/completions", json=body)
                if r.status_code != 200:
                    errors[rid] = f"HTTP {r.status_code}: {r.text[:300]}"
                    return rid, None
                return rid, r.json()["choices"][0]["token_ids"]
            except Exception as e:  # noqa: BLE001 - recorded per request
                errors[rid] = f"{type(e).__name__}: {e}"
                return rid, None

        async def go():
            limits = httpx.Limits(max_connections=len(bodies) + 4)
            async with httpx.AsyncClient(base_url=self.base, timeout=self.args.request_timeout,
                                         limits=limits) as client:
                if mode == "all":
                    return await asyncio.gather(*(one(client, k, b) for k, b in bodies.items()))
                return [await one(client, k, b) for k, b in bodies.items()]

        out = dict(asyncio.run(go()))
        for rid, err in errors.items():
            print(f"   [{self.name}] {rid}: {err}", flush=True)
        return out


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #

def run(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    image_bodies = {}
    for pair in pairs:
        jpeg = (Path(args.images) / pair["file_name"]).read_bytes()
        image_bodies[pair["pair_id"]] = image_body(args.model, jpeg, pair["question"])
    text_bodies = {f"text{i}": text_body(args.model, p) for i, p in enumerate(TEXT_PROMPTS)}
    # Text requests interleaved between the image requests, so a concurrent
    # pass batches both kinds together.
    mixed: dict[str, dict] = {}
    texts = list(text_bodies.items())
    for i, (rid, body) in enumerate(image_bodies.items()):
        mixed[rid] = body
        if i % 2 == 1 and texts:
            k, v = texts.pop(0)
            mixed[k] = v
    mixed.update(texts)

    results: dict[str, dict] = {}
    baseline: dict[str, list[int]] = {}

    def run_config(name: str, env: dict[str, str], passes: tuple[str, ...]) -> dict:
        print(f"\n=== {name}: {env} passes {passes} ===", flush=True)
        t0 = time.monotonic()
        with Server(args, name, env) as srv:
            start_s = round(time.monotonic() - t0, 1)
            before = srv.metrics()
            pass_rows = []
            for n, mode in enumerate(passes):
                got = srv.run_pass(mixed, mode)
                if name == "baseline" and n == 0:
                    missing = [k for k, v in got.items() if v is None]
                    if missing:
                        raise SystemExit(f"baseline failed for {missing}; see {srv.log_path}")
                    baseline.update({k: list(v) for k, v in got.items()})
                verdict = compare(baseline, got)
                verdict["mode"] = mode
                pass_rows.append(verdict)
                print(f"   pass {n} ({mode}): {verdict['identical']}/{verdict['requests']} "
                      f"identical to baseline", flush=True)
            after = srv.metrics()
        sb, sa = before.get("scheduler", {}), after.get("scheduler", {})
        mm = after.get("multimodal") or {}
        row = {
            "env": env, "passes": pass_rows, "startup_seconds": start_s,
            "preemptions": (sa.get("preemptions_total") or 0) - (sb.get("preemptions_total") or 0),
            "kv_blocks": after.get("allocator", {}).get("num_blocks"),
            "tiles_encoded": mm.get("tiles_encoded_total"),
            "image_cache": {k: (mm.get("image_cache") or {}).get(k)
                            for k in ("hits_total", "misses_total", "evictions_total")},
            "lazy_skips": mm.get("lazy_skips_total"),
            "prefix_cache_blocks_reused": sa.get("cache_blocks_reused"),
            "pass": all(p["pass"] for p in pass_rows),
        }
        results[name] = row
        return row

    for name, (env, passes) in CONFIGS.items():
        run_config(name, env, passes)

    # Preemption: shrink the pool until the server reports one.
    preempted = False
    for blocks in args.preempt_kv_blocks:
        row = run_config(f"preempt_{blocks}", {**PREEMPT_ENV, "SERVING_KV_BLOCKS": str(blocks)},
                         ("all",))
        print(f"   preemptions: {row['preemptions']}", flush=True)
        if row["preemptions"] > 0:
            preempted = True
            break

    # ---- against G2 and the Hugging Face reference ----------------------------
    g2_check = {"skipped": True, "pass": True,
                "note": "no --g2 file given; the baseline was not tied to gate G2"}
    if args.g2:
        g2 = json.loads(Path(args.g2).read_text())
        rows = {r["pair_id"]: r["our_output_ids"]
                for r in g2["variants"][args.position_ids]["rows"]}
        verdict = compare(rows, {k: baseline.get(k) for k in rows})
        g2_check = {"skipped": False, "variant": args.position_ids,
                    "g2_variant_passed": bool(
                        g2["variant_pass"].get(args.position_ids)
                        or g2.get("variant_pass_vs_fp32", {}).get(args.position_ids)),
                    **verdict}
        print(f"\nbaseline vs G2 ({args.position_ids}): {verdict['identical']}/"
              f"{verdict['requests']} identical", flush=True)
    hf_check = None
    if args.reference:
        ref = {r["pair_id"]: r["output_ids"]
               for r in json.loads(Path(args.reference).read_text())["results"]}
        v = compare(ref, {k: baseline.get(k) for k in ref})
        hf_check = {"requests": v["requests"], "identical": v["identical"],
                    "first_divergences": {m["request"]: m["first_divergence"]
                                          for m in v["mismatches"]},
                    "note": "context only; gate G2 decides the Hugging Face comparison"}
        print(f"baseline vs Hugging Face fp16: {v['identical']}/{v['requests']} identical "
              "(context)", flush=True)

    invariance = all(r["pass"] for r in results.values())
    out = {
        "provenance": provenance(args), "gate": "G3", "max_new_tokens": MAX_NEW_TOKENS,
        "requests_per_pass": len(mixed), "image_requests": len(image_bodies),
        "text_requests": len(text_bodies),
        "configs": results, "baseline_token_ids": baseline,
        "invariance_pass": invariance,
        "preemption_forced": preempted,
        "baseline_vs_g2": g2_check, "baseline_vs_hf_fp16": hf_check,
        "pass": bool(invariance and preempted and g2_check["pass"]),
    }
    path = out_dir / "g3_gate.json"
    path.write_text(json.dumps(out, indent=1))
    for name, r in results.items():
        print(f"{name:>14}: {'ok' if r['pass'] else 'MISMATCH'}  preemptions {r['preemptions']}")
    if not preempted:
        print("no configuration preempted: the preemption path was NOT exercised; "
              "pass smaller --preempt-kv-blocks")
    print(f"G3 {'PASS' if out['pass'] else 'FAIL'} -> {path}")
    return 0 if out["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="directory holding the COCO val2017 JPEGs")
    ap.add_argument("--out", required=True, help="directory for g3_gate.json and server logs")
    ap.add_argument("--g2", help="g2_gate.json: the baseline must equal its outputs")
    ap.add_argument("--reference", help="reference_fp16.json, recorded as context")
    ap.add_argument("--position-ids", choices=("arange", "hf_fp16"), default="hf_fp16",
                    help="vision position ids the server uses (FINDINGS V-011); must be the "
                         "G2 variant the baseline is compared with")
    ap.add_argument("--pairs", default=str(ROOT / "bench" / "vlm" / "gate_pairs.json"))
    ap.add_argument("--model", default="smolvlm2")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--preempt-kv-blocks", type=lambda s: [int(x) for x in s.split(",")],
                    default=[640, 480, 360, 280, 220],
                    help="KV pool sizes (blocks of 16 tokens) to try, largest first, until "
                         "the server reports a preemption")
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
