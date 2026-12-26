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
    lazy          caches on plus lazy mode; same three passes. With the image
                  cache on, a repeated image is an image-cache HIT, and a hit
                  is taken before lazy mode is consulted, so this
                  configuration checks the combination but never skips lazily
    lazy_no_image_cache
                  prefix cache on, lazy mode on, image cache OFF; same three
                  passes. This is the configuration that takes the lazy path:
                  on the repeat of a prompt nothing holds the image's vectors,
                  the prefix cache holds key-value state for the whole first
                  run, and the encoder is skipped for every pair whose prompt
                  has a 16-token block boundary after the image (see LAZY MODE
                  below). It only counts if the server's own counter shows at
                  least one lazy skip
    tile_cap      at most 4 tiles encoded per scheduler step, all together
    preempt       a KV pool too small for the concurrent load, so requests are
                  preempted and recomputed; the configuration only counts if
                  the server's own counter shows at least one preemption

PASS RULE (changed after the first run; docs/vlm/FINDINGS.md V-021)
-------------------------------------------------------------------
  1. In every configuration and every pass, each request (image and text
     alike) either
       (a) returns token ids identical to the baseline's, or
       (b) first differs from the baseline at a MEASURED NEAR-TIE: at that
           position our fp16 model's two largest logits differ by less than
           0.05, AND the baseline's token and the differing run's token are
           exactly those two.
     A request with no answer, a difference past the end of either output, or
     a difference whose margin could not be measured is a failure.
  2. The baseline equals gate G2's output for the same encoder position-id
     variant (`--g2 g2_gate.json`), pair by pair. This ties the HTTP path to
     the Hugging Face comparison G2 made. Skipped, and reported as skipped,
     when `--g2` is not given.
  3. A preempt configuration actually preempted.
  4. The lazy_no_image_cache configuration actually skipped an encode lazily.

The strict count (identical N of M) is kept per pass next to the verdict, so
the artifact shows both readings.

WHY 1(b), AND HOW THE MARGIN IS MEASURED
----------------------------------------
None of these knobs changes the arithmetic of a request, but several change
the SHAPE of the tensors it is computed in (chunk boundaries, other requests
in the batch). In fp16 that moves the last bit of a logit, and where two
logits are nearly equal the argmax flips. The first run showed exactly that
and nothing else: every image difference sat on one of three positions whose
fp32 margin is below 0.007.

The gate measures the margin itself, for every differing request, AFTER every
server process has exited (so the GPU holds one model at a time):

  * our model is loaded in-process the way the server loads it (`LlamaServing`,
    `PagedTorchBackend`, the vision encoder with the same position ids);
  * the request's inputs are rebuilt with the server's own code: the same
    JPEG bytes through `MultimodalRuntime.inspect` and `.preprocess`, the
    prompt through `build_chat_virtual_ids` (text requests through
    `HFChatTokenizer.encode_chat`), the tiles through the encoder in one call.
    The server reports the prompt's length (`usage.prompt_tokens`); a rebuilt
    prompt of a different length voids the measurement;
  * the prompt is prefilled whole and the baseline's tokens are fed one at a
    time up to the first differing position (teacher forcing), which is the
    baseline configuration's own shape. The logits there give the top-2
    margin and the two top token ids.

Where `--reference-fp32` covers the position (image pairs, and only while the
baseline equals the fp32 output up to it), the Hugging Face fp32 margin is
recorded next to ours as a second, independent reading. It does not decide.

LAZY MODE: WHEN IT CAN TRIGGER (serving/scheduler/encode_stage.py `enter`)
--------------------------------------------------------------------------
The encode stage consults lazy mode only for an image that is NOT in the image
cache, and skips the encoder only if the prefix cache matches a prefix that
ends after the image's last position. The prefix cache shares whole 16-token
blocks and always leaves at least the last token to compute, so for an exact
repeat of a prompt of length L the match is the largest multiple of 16 below
L. About a dozen tokens follow the image (one marker, the question, the turn
ending), so most pairs qualify and a few do not. Those few encode normally.

The Hugging Face fp16 reference is also compared with the baseline and the
count is recorded, as context. It does not decide this gate: G2 does that.

    python scripts/vlm/g3_gate.py --weights W --images COCO_DIR \\
        --g2 results/vlm/m3/GPU/g2_gate.json \\
        --reference results/vlm/m0/GPU/reference_fp16.json \\
        --reference-fp32 results/vlm/m0/GPU/reference_fp32.json \\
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
TEXT_MAX_TOKENS = 32
GIB = 1024 ** 3
NEAR_TIE_MARGIN = 0.05
TOP_K = 5                       # logits recorded per measured position
BLOCK = 16
MEASURE_BLOCKS = 640            # 10,240 positions: the server's 8,192-token prompt cap plus output
FACTORY = "serving.server.app:build_default_app"
TEXT_PROMPTS = [
    "Name three colours.", "What is two plus two?", "Write one sentence about the sea.",
    "What is the capital of France?", "List two fruits.", "Say hello in Spanish.",
    "What day comes after Monday?", "Name a planet.", "What is water made of?",
    "Give one synonym for fast.",
]

COLD = {"SERVING_PREFIX_CACHE": "0", "SERVING_IMAGE_CACHE_BYTES": "0"}
WARM = {"SERVING_PREFIX_CACHE": "1", "SERVING_IMAGE_CACHE_BYTES": str(2 * GIB)}

# The configuration that must show lazy skips (see LAZY MODE in the docstring).
LAZY_CONFIG = "lazy_no_image_cache"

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
    LAZY_CONFIG: ({"SERVING_PREFIX_CACHE": "1", "SERVING_IMAGE_CACHE_BYTES": "0",
                   "SERVING_MAX_PREFILL_TOKENS": "512", "SERVING_IMAGE_CACHE_LAZY": "1"},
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
        "reference_fp32": str(args.reference_fp32) if args.reference_fp32 else None,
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
    return {"model": model, "stream": False, "temperature": 0.0, "max_tokens": TEXT_MAX_TOKENS,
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


def measure_key(request: str, position: int) -> str:
    return f"{request}@{position}"


def measurable(row: dict) -> bool:
    """Can a margin be measured for this mismatch at all? Not for a missing
    answer, and not when one output simply ends where the other goes on."""
    pos = row["first_divergence"]
    return (not row["missing"] and row["got"] is not None
            and pos < len(row["want"]) and pos < len(row["got"]))


def fp32_reading(want: list[int], got_token: int, position: int, ref32: dict | None) -> dict:
    """
    The Hugging Face fp32 margin at `position`, from `reference_fp32.json`. That
    file holds margins along fp32's OWN greedy output, so the number describes
    this position only while the baseline equals the fp32 output before it.
    """
    if ref32 is None:
        return {"available": False, "why": "no fp32 reference for this request"}
    out, margins = ref32["output_ids"], ref32["top2_margin"]
    if position >= len(margins) or position >= len(out):
        return {"available": False, "why": "position is past the end of the fp32 output"}
    if list(want[:position]) != list(out[:position]):
        return {"available": False,
                "why": "the baseline differs from the fp32 output before this position"}
    runner = (ref32.get("runner_up_ids") or [None] * (position + 1))[position]
    return {"available": True, "margin": margins[position], "fp32_token": out[position],
            "fp32_runner_up": runner,
            "tokens_are_fp32_top2": {want[position], got_token} == {out[position], runner},
            "near_tie": margins[position] < NEAR_TIE_MARGIN}


def judge_mismatch(row: dict, measurement: dict | None, ref32: dict | None = None) -> dict:
    """
    Rule 1(b) for one mismatch row of `compare`. `measurement` is what
    `measure_position` returned for this request and position (None if nothing
    was measured). Returns the row's `near_tie` verdict and what it rests on.
    """
    pos = row["first_divergence"]
    if not measurable(row):
        why = ("no answer" if row["missing"] or row["got"] is None
               else "one output ends where the other continues")
        return {"near_tie": False, "why": why}
    base_tok, got_tok = row["want"][pos], row["got"][pos]
    out = {"baseline_token": base_tok, "got_token": got_tok,
           "fp32": fp32_reading(row["want"], got_tok, pos, ref32)}
    if measurement is None or measurement.get("error"):
        out.update(near_tie=False, why="margin not measured: " + (
            (measurement or {}).get("error") or "no in-process measurement"))
        return out
    top2 = list(measurement["top_ids"][:2])
    margin = measurement["margin"]
    got_in, base_in = got_tok in top2, base_tok in top2
    out.update({
        "margin": margin, "top2_ids": top2, "top_ids": measurement["top_ids"],
        "top_logits": measurement["top_logits"],
        "got_token_in_top2": got_in, "baseline_token_in_top2": base_in,
        "baseline_prefix_reproduced": measurement.get("forced_reproduced"),
        "near_tie_margin": NEAR_TIE_MARGIN,
    })
    if not got_in:
        why = "the differing token is not one of our two top tokens"
    elif not base_in:
        why = "the baseline token is not one of our two top tokens"
    elif not margin < NEAR_TIE_MARGIN:
        why = f"top-2 margin {margin} is not below {NEAR_TIE_MARGIN}"
    else:
        why = f"top-2 margin {margin} is below {NEAR_TIE_MARGIN} and the two tokens are the top two"
    out.update(near_tie=got_in and base_in and margin < NEAR_TIE_MARGIN, why=why)
    return out


def apply_rule(verdict: dict, measurements: dict[str, dict],
               refs32: dict[str, dict] | None = None) -> dict:
    """
    Turn a strict `compare` verdict into the gate's verdict, in place: `pass`
    becomes "every request is identical or first differs at a measured
    near-tie". The strict reading stays in `strict_pass` and `identical`.
    """
    verdict["strict_pass"] = not verdict["mismatches"]
    accepted = 0
    for row in verdict["mismatches"]:
        m = measurements.get(measure_key(row["request"], row["first_divergence"]))
        row["judgement"] = judge_mismatch(row, m, (refs32 or {}).get(row["request"]))
        accepted += row["judgement"]["near_tie"]
    verdict["near_tie_accepted"] = accepted
    verdict["not_near_tie"] = len(verdict["mismatches"]) - accepted
    verdict["pass"] = verdict["not_near_tie"] == 0
    return verdict


def gate_pass(invariance: bool, preempted: bool, lazy_exercised: bool, g2_pass: bool) -> bool:
    return bool(invariance and preempted and lazy_exercised and g2_pass)


# --------------------------------------------------------------------------- #
# the in-process margin measurement (after every server has exited)
# --------------------------------------------------------------------------- #

def measure_position(session, prompt_ids: list[int], vectors: dict | None,
                     forced: list[int]) -> dict:
    """
    Prefill `prompt_ids` whole, feed `forced` one token at a time, and describe
    the logits that choose the NEXT token: the `TOP_K` largest, and the margin
    between the top two. `session` is a `PagedSession` (or anything with its
    `prefill` and `decode`). `forced_reproduced` counts how many of the forced
    tokens were also our own top choice, which says how closely this in-process
    run follows the server's baseline.
    """
    import torch

    with torch.inference_mode():
        logits = session.prefill(list(prompt_ids), image_vectors=vectors)
        same = 0
        for t in forced:
            same += int(torch.argmax(logits).item()) == int(t)
            logits = session.decode(int(t))
        vals, ids = torch.topk(logits.float(), min(TOP_K, logits.shape[-1]))
    vals, ids = [float(v) for v in vals.tolist()], [int(i) for i in ids.tolist()]
    return {"top_ids": ids, "top_logits": [round(v, 5) for v in vals],
            "margin": round(vals[0] - vals[1], 5),
            "forced_reproduced": f"{same}/{len(forced)}"}


class InProcess:
    """Our model in this process, with inputs built by the server's own code."""

    def __init__(self, args):
        import torch
        from transformers import AutoTokenizer

        from serving.backends.paged_torch import PagedTorchBackend
        from serving.memory.allocator import BlockAllocator
        from serving.model.llama import LlamaServing
        from serving.model.loader import load_config, load_llama_weights
        from serving.model.profile import profile_of
        from serving.server.app import HFChatTokenizer

        self.torch, self.args, self.device = torch, args, args.device
        self.cfg = cfg = load_config(args.weights)
        self.profile = profile_of(cfg)
        t0 = time.perf_counter()
        # Same calls as serving/server/app.py `build_default_app`.
        self.model = LlamaServing(
            load_llama_weights(args.weights, cfg, device=self.device), cfg, device=self.device)
        self.backend = PagedTorchBackend(
            num_layers=cfg["num_hidden_layers"], num_blocks=MEASURE_BLOCKS, block_size=BLOCK,
            n_kv_heads=cfg["num_key_value_heads"], n_heads=cfg["num_attention_heads"],
            head_dim=cfg["head_dim"], device=self.device)
        self.alloc = BlockAllocator(num_blocks=MEASURE_BLOCKS, block_size=BLOCK)
        self.tok = HFChatTokenizer(AutoTokenizer.from_pretrained(args.weights),
                                   profile=self.profile)
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self._vision = None
        self._mm = None

    def _image_path(self):
        """The vision encoder and the HTTP layer's image runtime, built on first use."""
        if self._vision is None:
            torch = self.torch
            from serving.model import siglip
            from serving.model.loader import load_vision_weights
            from serving.model.vision import VisionEncoder
            from serving.multimodal.preprocess import load_image_processor
            from serving.server.multimodal import MultimodalConfig, MultimodalRuntime

            v_dtype = getattr(torch, os.environ.get("SERVING_VISION_DTYPE", "float16"))
            self._vision = VisionEncoder(
                load_vision_weights(self.args.weights, device=self.device, dtype=v_dtype,
                                    profile=self.profile),
                out_dtype=torch.float16,
                position_ids=(siglip.hf_position_ids(torch.float16)
                              if self.args.position_ids == "hf_fp16" else None))
            self._mm = MultimodalRuntime(
                load_image_processor(self.args.weights),
                MultimodalConfig(tokens_per_tile=self._vision.tokens_per_tile,
                                 preprocess_workers=1))
        return self._vision, self._mm

    def text_inputs(self, prompt: str) -> tuple[list[int], None]:
        return self.tok.encode_chat([{"role": "user", "content": prompt}]), None

    def image_inputs(self, jpeg: bytes, question: str) -> tuple[list[int], dict]:
        """What `_prepare_images` and the executor's `_encode` make of one image
        request sent alone: prompt of virtual ids, and image hash -> vectors."""
        from serving.multimodal import prompt as mm_prompt

        vision, mm = self._image_path()
        info = mm.inspect(jpeg)
        ids = mm_prompt.build_chat_virtual_ids(
            [("user", [mm_prompt.ImagePart(0), question])], [(info.grid, info.key)],
            self.tok.encode_text)
        pixels, _ = mm.preprocess(jpeg, info)
        with self.torch.inference_mode():
            out = vision.encode(pixels)                    # every tile in one call
        return ids, {info.key: out.reshape(-1, out.shape[-1])}

    def measure(self, prompt_ids: list[int], vectors: dict | None, forced: list[int]) -> dict:
        from serving.engine_iface.runner import PagedSession

        session = PagedSession(self.alloc, self.model, self.backend)
        try:
            return measure_position(session, prompt_ids, vectors, forced)
        finally:
            session.free()

    def close(self) -> None:
        if self._mm is not None and self._mm.pool is not None:
            self._mm.pool.shutdown(wait=False)


def measure_all(args, wanted: dict[str, tuple[str, int]], baseline: dict[str, list[int]],
                inputs: dict[str, dict], server_prompt_tokens: dict[str, int | None]) -> dict:
    """
    Measure every position in `wanted` (key -> (request, position)). Never
    raises: a measurement that fails is recorded with an `error`, and the rule
    then counts that mismatch as not a near-tie.
    """
    out: dict[str, dict] = {}
    info: dict = {"positions": len(wanted)}
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu_free_bytes_before_load"], info["gpu_total_bytes"] = int(free), int(total)
            print(f"in-process model: {free / GIB:.1f} of {total / GIB:.1f} GiB free on the GPU "
                  "before loading", flush=True)
        ours = InProcess(args)
    except Exception as e:  # noqa: BLE001 - reported in the artifact; the gate then fails
        info["error"] = f"{type(e).__name__}: {e}"
        print(f"in-process model could not be loaded: {info['error']}", flush=True)
        return {"info": info, "measurements": {
            k: {"error": "in-process model could not be loaded"} for k in wanted}}
    info["load_seconds"] = ours.load_seconds
    built: dict[str, tuple[list[int], dict | None]] = {}
    for key, (rid, pos) in sorted(wanted.items()):
        try:
            if rid not in built:
                spec = inputs[rid]
                built[rid] = (ours.image_inputs(spec["jpeg"], spec["question"])
                              if spec["kind"] == "image" else ours.text_inputs(spec["prompt"]))
            ids, vectors = built[rid]
            served = server_prompt_tokens.get(rid)
            if served is not None and served != len(ids):
                out[key] = {"error": f"the rebuilt prompt has {len(ids)} tokens, the server "
                                     f"reported {served}"}
            else:
                out[key] = ours.measure(ids, vectors, baseline[rid][:pos])
                out[key]["prompt_tokens"] = len(ids)
                out[key]["prompt_tokens_reported_by_server"] = served
        except Exception as e:  # noqa: BLE001 - recorded per position
            out[key] = {"error": f"{type(e).__name__}: {e}"}
        m = out[key]
        print(f"   {key}: " + (m["error"] if m.get("error") else
                               f"margin {m['margin']} top ids {m['top_ids'][:2]} "
                               f"(baseline prefix reproduced {m['forced_reproduced']})"),
              flush=True)
    ours.close()
    try:
        info["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated()) \
            if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return {"info": info, "measurements": out}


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
        self.prompt_tokens: dict[str, int | None] = {}
        """Request id -> `usage.prompt_tokens` of its latest answer."""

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
                # The GPU memory is free only once the process is gone, and the
                # next server (or the in-process model) needs it.
                try:
                    self.proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    print(f"   [{self.name}] server did not exit after SIGKILL", flush=True)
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
                data = r.json()
                self.prompt_tokens[rid] = (data.get("usage") or {}).get("prompt_tokens")
                return rid, data["choices"][0]["token_ids"]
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
    inputs: dict[str, dict] = {}       # what each request was made of, for the measurement
    for pair in pairs:
        jpeg = (Path(args.images) / pair["file_name"]).read_bytes()
        image_bodies[pair["pair_id"]] = image_body(args.model, jpeg, pair["question"])
        inputs[pair["pair_id"]] = {"kind": "image", "jpeg": jpeg, "question": pair["question"]}
    text_bodies = {f"text{i}": text_body(args.model, p) for i, p in enumerate(TEXT_PROMPTS)}
    inputs.update({f"text{i}": {"kind": "text", "prompt": p}
                   for i, p in enumerate(TEXT_PROMPTS)})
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
    baseline_prompt_tokens: dict[str, int | None] = {}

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
                    baseline_prompt_tokens.update(srv.prompt_tokens)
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
            "lazy_requeues": mm.get("lazy_requeues_total"),
            "preprocess_skipped": (mm.get("preprocess") or {}).get("preprocess_skipped_total"),
            "prefix_cache_blocks_reused": sa.get("cache_blocks_reused"),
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
    lazy_skips = results[LAZY_CONFIG]["lazy_skips"] or 0
    lazy_exercised = lazy_skips > 0
    print(f"\nlazy skips in {LAZY_CONFIG}: {lazy_skips}", flush=True)

    # ---- near-ties: measured here, with every server process gone -------------
    # ---- against G2 ------------------------------------------------------------
    # Compared before the margins are measured, so that a position where the
    # baseline leaves G2 is measured with the others.
    g2_check = {"skipped": True, "pass": True,
                "note": "no --g2 file given; the baseline was not tied to gate G2"}
    g2_verdict = None
    if args.g2:
        g2 = json.loads(Path(args.g2).read_text())
        rows = {r["pair_id"]: r["our_output_ids"]
                for r in g2["variants"][args.position_ids]["rows"]}
        g2_verdict = compare(rows, {k: baseline.get(k) for k in rows})
        g2_check = {"skipped": False, "variant": args.position_ids, "rule": args.g2_rule,
                    "g2_variant_passed": bool(
                        g2["variant_pass"].get(args.position_ids)
                        or g2.get("variant_pass_vs_fp32", {}).get(args.position_ids)),
                    **g2_verdict}
        g2_check["strict_pass"] = g2_verdict["pass"]
        print(f"\nbaseline vs G2 ({args.position_ids}): {g2_verdict['identical']}/"
              f"{g2_verdict['requests']} identical", flush=True)

    wanted: dict[str, tuple[str, int]] = {}
    for row in results.values():
        for p in row["passes"]:
            for m in p["mismatches"]:
                if measurable(m):
                    wanted[measure_key(m["request"], m["first_divergence"])] = (
                        m["request"], m["first_divergence"])
    if g2_verdict is not None and args.g2_rule == "near_tie":
        for m in g2_verdict["mismatches"]:
            if measurable(m):
                wanted[measure_key(m["request"], m["first_divergence"])] = (
                    m["request"], m["first_divergence"])
    measured = {"info": {"positions": 0, "note": "nothing differed from the baseline"},
                "measurements": {}}
    if wanted:
        print(f"\n=== measuring the top-2 margin at {len(wanted)} differing position(s) ===",
              flush=True)
        measured = measure_all(args, wanted, baseline, inputs, baseline_prompt_tokens)
    refs32 = None
    if args.reference_fp32:
        f32 = json.loads(Path(args.reference_fp32).read_text())
        if f32.get("dtype") != "fp32":
            raise SystemExit("--reference-fp32 must be the fp32 run")
        refs32 = {r["pair_id"]: r for r in f32["results"]}
    for row in results.values():
        for p in row["passes"]:
            apply_rule(p, measured["measurements"], refs32)
        row["strict_pass"] = all(p["strict_pass"] for p in row["passes"])
        row["pass"] = all(p["pass"] for p in row["passes"])

    # ---- against the Hugging Face reference ----------------------------------
    if g2_verdict is not None and args.g2_rule == "near_tie":
        # The G2 output and the baseline agree before the differing position,
        # so the measurement (the baseline prefix fed in) describes both.
        apply_rule(g2_check, measured["measurements"], refs32)
        print(f"baseline vs G2 under the near-tie rule: {g2_check['near_tie_accepted']} "
              f"accepted, {g2_check['not_near_tie']} not near-ties", flush=True)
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
        "rule": {
            "request_passes_if": "identical to the baseline, or its first differing position "
                                 "is a measured near-tie",
            "near_tie": f"our fp16 top-2 logit margin at that position is below "
                        f"{NEAR_TIE_MARGIN} and the baseline token and the differing token "
                        "are our two top tokens",
            "near_tie_margin": NEAR_TIE_MARGIN,
            "also_required": ["a preemption happened", f"a lazy skip happened in {LAZY_CONFIG}",
                              "the baseline equals gate G2's output (when --g2 is given); "
                              "with --g2-rule near_tie a difference at a measured near-tie "
                              "is accepted, for a server whose attention backend is not "
                              "the one G2 ran on (FINDINGS V-027)"],
            "changed_after_first_run": "docs/vlm/FINDINGS.md V-021",
        },
        "requests_per_pass": len(mixed), "image_requests": len(image_bodies),
        "text_requests": len(text_bodies),
        "configs": results, "baseline_token_ids": baseline,
        "baseline_prompt_tokens": baseline_prompt_tokens,
        "near_tie_measurement": measured,
        "strict_invariance_pass": all(r["strict_pass"] for r in results.values()),
        "invariance_pass": invariance,
        "preemption_forced": preempted,
        "lazy_exercised": lazy_exercised, "lazy_config": LAZY_CONFIG, "lazy_skips": lazy_skips,
        "baseline_vs_g2": g2_check, "baseline_vs_hf_fp16": hf_check,
        "pass": gate_pass(invariance, preempted, lazy_exercised, g2_check["pass"]),
    }
    path = out_dir / "g3_gate.json"
    path.write_text(json.dumps(out, indent=1))
    for name, r in results.items():
        strict = " ".join(f"{p['identical']}/{p['requests']}" for p in r["passes"])
        near = sum(p["near_tie_accepted"] for p in r["passes"])
        bad = sum(p["not_near_tie"] for p in r["passes"])
        print(f"{name:>20}: {'ok' if r['pass'] else 'MISMATCH'}  identical {strict}  "
              f"near-ties accepted {near}  not near-ties {bad}  "
              f"preemptions {r['preemptions']}  lazy skips {r['lazy_skips']}")
    if not preempted:
        print("no configuration preempted: the preemption path was NOT exercised; "
              "pass smaller --preempt-kv-blocks")
    if not lazy_exercised:
        print(f"{LAZY_CONFIG} reported no lazy skip: the lazy path was NOT exercised")
    print(f"G3 {'PASS' if out['pass'] else 'FAIL'} -> {path}")
    return 0 if out["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="directory holding the COCO val2017 JPEGs")
    ap.add_argument("--out", required=True, help="directory for g3_gate.json and server logs")
    ap.add_argument("--g2-rule", choices=["strict", "near_tie"], default="strict",
                    help="strict: the baseline must equal G2's output (same attention "
                         "backend as G2). near_tie: a difference at a measured near-tie is "
                         "accepted (a different backend, e.g. FlashInfer)")
    ap.add_argument("--g2", help="g2_gate.json: the baseline must equal its outputs")
    ap.add_argument("--reference", help="reference_fp16.json, recorded as context")
    ap.add_argument("--reference-fp32",
                    help="reference_fp32.json: its top-2 margin is recorded next to ours at "
                         "each differing position, as a second reading")
    ap.add_argument("--device", default="cuda:0",
                    help="device for the in-process margin measurement")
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
