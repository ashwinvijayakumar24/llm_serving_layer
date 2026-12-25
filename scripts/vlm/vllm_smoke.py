"""
Does the pinned vLLM actually serve SmolVLM2 with an image?

The plan could only confirm this from vLLM's documentation, model registry and
test configuration. This script confirms it by running: start `vllm serve`,
send a few of the gate pairs as OpenAI-style requests with a base64 image, and
record what came back.

What it records, and why each matters later:

  prompt_tokens   vLLM's own count of prompt positions. It must equal the
                  Hugging Face processor's count for the same image and
                  question, or the comparison arm (E6) is not serving the same
                  workload as ours.
  text            Compared with the Hugging Face fp16 reference when that file
                  exists. Informational: vLLM uses its own kernels, so a late
                  divergence is not a failure.
  wall seconds    First rough number for image time-to-first-token on vLLM.

Run under the vLLM environment's Python (it is both server and client here):

    $STORE/envs/vlm-vllm/bin/python scripts/vlm/vllm_smoke.py \
        --weights W --images D --out results/vlm/m0/GPU/vllm_smoke
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
VLLM_MODULE = "vllm.entrypoints.cli.main"   # same entry point as bench/xengine/engines.py
MODEL_NAME = "smolvlm2"


def _get(url: str, timeout: float = 5.0) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:  # noqa: BLE001 - not up yet
        return 0


def _post(url: str, body: dict, timeout: float = 300.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error_body": e.read().decode(errors="replace")[:2000]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--pairs", default=str(ROOT / "bench" / "vlm" / "gate_pairs.json"))
    ap.add_argument("--reference", help="reference_fp16.json to compare text against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--startup-timeout", type=float, default=900.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server_vllm.log"
    cmd = [sys.executable, "-m", VLLM_MODULE, "serve", args.weights,
           "--served-model-name", MODEL_NAME, "--port", str(args.port),
           "--max-model-len", "8192", "--dtype", "half",
           "--limit-mm-per-prompt.image", "1",
           "--gpu-memory-utilization", "0.6"]
    result: dict = {"command": cmd, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import vllm

        result["vllm_version"] = vllm.__version__
    except Exception as e:  # noqa: BLE001
        result["vllm_version"] = f"not importable: {type(e).__name__}: {e}"

    base = f"http://127.0.0.1:{args.port}"
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    try:
        while _get(f"{base}/health") != 200:
            if server.poll() is not None:
                result.update(served=False, failure=f"server exited with code {server.returncode}")
                break
            if time.perf_counter() - t0 > args.startup_timeout:
                result.update(served=False, failure="startup timeout")
                break
            time.sleep(3)
        else:
            result["startup_seconds"] = round(time.perf_counter() - t0, 1)
            reference = {}
            if args.reference and Path(args.reference).exists():
                reference = {r["pair_id"]: r
                             for r in json.loads(Path(args.reference).read_text())["results"]}
            pairs = json.loads(Path(args.pairs).read_text())["pairs"][:args.n]
            rows = []
            for pair in pairs:
                raw = (Path(args.images) / pair["file_name"]).read_bytes()
                url = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
                body = {"model": MODEL_NAME, "temperature": 0, "max_tokens": 64,
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                            {"type": "text", "text": pair["question"]}]}]}
                t1 = time.perf_counter()
                status, resp = _post(f"{base}/v1/chat/completions", body)
                row = {"pair_id": pair["pair_id"], "status": status,
                       "wall_seconds": round(time.perf_counter() - t1, 3)}
                if status == 200:
                    row["text"] = resp["choices"][0]["message"]["content"]
                    row["finish_reason"] = resp["choices"][0].get("finish_reason")
                    row["usage"] = resp.get("usage")
                    ref = reference.get(pair["pair_id"])
                    if ref:
                        row["hf_prompt_len"] = ref["prompt_len"]
                        row["prompt_tokens_match_hf"] = (
                            (resp.get("usage") or {}).get("prompt_tokens") == ref["prompt_len"])
                        row["hf_text"] = ref["output_text"]
                        row["text_matches_hf"] = row["text"].strip() == ref["output_text"].strip()
                else:
                    row["error"] = resp
                rows.append(row)
                print(json.dumps(row)[:400])
            result.update(served=all(r["status"] == 200 for r in rows), requests=rows)
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)

    result["server_log_tail"] = log_path.read_text(errors="replace").splitlines()[-40:]
    (out / "vllm_smoke.json").write_text(json.dumps(result, indent=1))
    print(f"served={result.get('served')} -> {out / 'vllm_smoke.json'}")
    return 0 if result.get("served") else 1


if __name__ == "__main__":
    raise SystemExit(main())
