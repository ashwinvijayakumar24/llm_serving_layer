"""
Gate G2: does our fp16 stack generate the tokens Hugging Face fp16 generates,
given the same input ids and the same pixel tensor?

For each of the 20 gate pairs this script takes the exact tensors the reference
saw (stashed by `hf_reference.py --dtype fp32 --stash DIR`), and runs our
serving-internal path on them:

    pixel tensor --our fp16 encoder--> image vectors
    input ids with a virtual id at each image position
        --PagedSession (paged KV, embedding override)--> greedy tokens

and compares with `reference_fp16.json`, the Hugging Face fp16 run.

PASS RULE (plan section 3.7)
----------------------------
Primary: all 20 outputs are token-identical.

Fallback, used only if the primary rule fails. The reference's own continuation
is fed to our model one position at a time (teacher forcing), so one difference
cannot cascade into every later token. All three must hold:

  1. the first generated token matches in all 20 pairs;
  2. our top choice equals the reference token on at least 99% of the
     positions (20 pairs x 64 tokens = 1,280 when no pair stops early);
  3. every disagreement is a near-tie: the fp32 reference's top two logits
     differ by less than 0.05 at that position.

Where the fp32 margin in rule 3 comes from: `reference_fp32.json` holds the
margins along fp32's OWN greedy path. They describe the teacher-forced position
only while the fp32 and fp16 outputs are still identical up to it. With
`--hf-teacher-force` (the sbatch file passes it) the script instead loads the
Hugging Face model in fp32 and teacher-forces the fp16 continuation, which
gives the exact margin at every position. A disagreement whose fp32 margin
cannot be established counts as NOT a near-tie.

THE POSITION-ID QUESTION (docs/vlm/FINDINGS.md V-011)
-----------------------------------------------------
A half-precision Hugging Face model does not use position ids 0 to 728 in its
vision encoder. So our encoder is run both ways and both results are recorded:

  hf_fp16   the ids the fp16 reference uses (`siglip.hf_position_ids`). Same
            weights, pixels, ids and number format: any difference is our code.
  arange    ids 0 to 728, what the fp32 model uses and what the server does by
            default.

`--pass-on` says what decides the exit status. The default, `both`, asks two
questions (docs/vlm/FINDINGS.md V-017, V-018): is our pipeline wired like
Hugging Face's (`hf_fp16` ids against the fp16 reference), and is it faithful
to the model (`arange` ids against the fp32 reference)? A disagreement counts
as a near-tie when the reference's own top-2 margin or the fp32 margin at that
position is below the threshold.

CONTROLS: PROOF THAT THE GATE CAN FAIL
--------------------------------------
  swapped image   each pair is re-run with another pair's image vectors (same
                  tile count, different picture). The output must change.
  shuffled tiles  each pair is re-run with its tiles' vectors rotated by one
                  tile. The gate rule applied to those outputs must FAIL.

    python scripts/vlm/g2_gate.py --weights W --stash STASH \\
        --reference results/vlm/m0/GPU/reference_fp16.json \\
        --reference-fp32 results/vlm/m0/GPU/reference_fp32.json \\
        --hf-teacher-force --out results/vlm/m3/GPU/g2_gate.json

Exit status 0 means the gate passed and both controls behaved.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path[:0] = [str(ROOT)]

from serving.multimodal import virtual_ids as vids  # noqa: E402

IMAGE_TOKEN_ID = 49190
MAX_NEW_TOKENS = 64
BLOCK = 16
NUM_BLOCKS = 1024               # 16,384 token positions: far more than one pair needs
MIN_AGREEMENT = 0.99
NEAR_TIE_MARGIN = 0.05
SWAP_MIN_CHANGED = 0.75
VARIANTS = ("hf_fp16", "arange")


def provenance(args) -> dict:
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return None

    info = {
        "git_sha": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_qos": os.environ.get("SLURM_JOB_QOS"),
        "node": platform.node(),
        "python": platform.python_version(),
        "weights": str(args.weights),
        "stash": str(args.stash),
        "reference": str(args.reference),
        "reference_fp32": str(args.reference_fp32) if args.reference_fp32 else None,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for mod in ("torch", "transformers", "tokenizers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001 - record the failure, do not hide it
            info[mod] = f"not importable: {type(e).__name__}"
    try:
        import torch

        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_properties(0).name
    except Exception:  # noqa: BLE001
        pass
    return info


# --------------------------------------------------------------------------- #
# pure helpers (no torch): unit-testable on any machine
# --------------------------------------------------------------------------- #

def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def to_virtual(input_ids: list[int], key: int) -> list[int]:
    """The reference's input ids with the k-th 49190 replaced by virtual id k."""
    n = sum(1 for t in input_ids if t == IMAGE_TOKEN_ID)
    virtual = iter(vids.virtual_ids(key, n, 0))
    return [next(virtual) if t == IMAGE_TOKEN_ID else t for t in input_ids]


def fp32_margins_along_reference(ref16: dict, ref32: dict | None) -> list[float | None]:
    """
    The fp32 margin at each position of the fp16 continuation, from the fp32
    reference FILE. Valid only while both outputs agree on everything before
    the position; None afterwards.
    """
    out16 = ref16["output_ids"]
    if ref32 is None:
        return [None] * len(out16)
    div = first_divergence(out16, ref32["output_ids"])
    valid = len(out16) if div is None else div + 1       # position `div` itself is valid
    margins = ref32["top2_margin"]
    return [margins[i] if i < valid and i < len(margins) else None for i in range(len(out16))]


def judge(rows: list[dict]) -> dict:
    """
    Apply the pass rule. Each row: `ref_output_ids`, `our_output_ids`,
    `teacher_forced_top1`, `fp32_margin` (one entry per reference position,
    None where unknown).
    """
    n = len(rows)
    identical = sum(r["ref_output_ids"] == r["our_output_ids"] for r in rows)
    first_ok = sum(bool(r["ref_output_ids"]) and bool(r["teacher_forced_top1"])
                   and r["ref_output_ids"][0] == r["teacher_forced_top1"][0] for r in rows)
    positions = agreed = 0
    disagreements = []
    for r in rows:
        for pos, (ours, ref) in enumerate(
                zip(r["teacher_forced_top1"], r["ref_output_ids"], strict=True)):
            positions += 1
            if ours == ref:
                agreed += 1
                continue
            margin = r["fp32_margin"][pos]
            # The reference's OWN top-2 margin at this position, where the row
            # carries it. Teacher forcing follows the reference's path, so it is
            # valid at every position. A reference that was itself undecided
            # (FINDINGS V-018: an exact 0.0 tie) is a near-tie whatever fp32 says.
            own = (r.get("ref_margin") or [None] * (pos + 1))[pos]
            known = [m for m in (margin, own) if m is not None]
            disagreements.append({
                "pair_id": r["pair_id"], "position": pos, "reference_token": ref,
                "our_token": ours, "fp32_margin": margin, "ref_margin": own,
                "near_tie": bool(known) and min(known) < NEAR_TIE_MARGIN})
    agreement = agreed / positions if positions else 0.0
    not_near = [d for d in disagreements if not d["near_tie"]]
    primary = n > 0 and identical == n
    fallback = (n > 0 and first_ok == n and agreement >= MIN_AGREEMENT and not not_near)
    return {
        "pairs": n, "identical_outputs": identical, "primary_pass": primary,
        "fallback": {
            "first_token_matches": first_ok, "positions": positions, "agreed": agreed,
            "agreement": round(agreement, 6), "min_agreement": MIN_AGREEMENT,
            "disagreements": len(disagreements),
            "disagreements_not_near_tie": len(not_near),
            "near_tie_margin": NEAR_TIE_MARGIN,
            "pass": fallback,
        },
        "pass": primary or fallback,
        "rule_used": "primary" if primary else ("fallback" if fallback else "none"),
        "disagreement_detail": disagreements,
    }


def swap_partner(i: int, tiles: list[int], shas: list[str]) -> int | None:
    """Another pair with the same tile count and a different picture."""
    n = len(tiles)
    for step in range(1, n):
        j = (i + step) % n
        if tiles[j] == tiles[i] and shas[j] != shas[i]:
            return j
    return None


# --------------------------------------------------------------------------- #
# our stack
# --------------------------------------------------------------------------- #

class Ours:
    def __init__(self, weights_dir: str, device: str):
        import torch

        from serving.backends.paged_torch import PagedTorchBackend
        from serving.memory.allocator import BlockAllocator
        from serving.model import siglip
        from serving.model.llama import LlamaServing
        from serving.model.loader import load_config, load_llama_weights, load_vision_weights
        from serving.model.profile import profile_of
        from serving.model.vision import VisionEncoder

        self.torch = torch
        cfg = load_config(weights_dir)
        self.profile = profile_of(cfg)
        if self.profile.image_token_id != IMAGE_TOKEN_ID:
            raise SystemExit(f"profile {self.profile.name} has image token "
                             f"{self.profile.image_token_id}, expected {IMAGE_TOKEN_ID}")
        t0 = time.perf_counter()
        self.model = LlamaServing(
            load_llama_weights(weights_dir, cfg, device=device, dtype=torch.float16),
            cfg, device=device)
        vw = load_vision_weights(weights_dir, device=device, dtype=torch.float16,
                                 profile=self.profile)
        self.encoders = {
            "arange": VisionEncoder(vw, out_dtype=torch.float16),
            "hf_fp16": VisionEncoder(vw, out_dtype=torch.float16,
                                     position_ids=siglip.hf_position_ids(torch.float16)),
        }
        self.position_ids_differ = int(
            (siglip.hf_position_ids(torch.float16)
             != siglip.hf_position_ids(torch.float32)).sum())
        self.load_seconds = round(time.perf_counter() - t0, 2)
        self.backend = PagedTorchBackend(
            num_layers=cfg["num_hidden_layers"], num_blocks=NUM_BLOCKS, block_size=BLOCK,
            n_kv_heads=cfg["num_key_value_heads"], n_heads=cfg["num_attention_heads"],
            head_dim=cfg["head_dim"], device=device)
        self.alloc = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK)
        self.stop_ids = self.model.stop_ids

    def encode(self, variant: str, pixel_values):
        """`(1, n_tiles, 3, 384, 384)` fp32 -> `(n_tiles * 81, hidden)` fp16."""
        with self.torch.inference_mode():
            out = self.encoders[variant].encode(pixel_values[0])
        return out.reshape(-1, out.shape[-1])

    def _session(self):
        from serving.engine_iface.runner import PagedSession

        return PagedSession(self.alloc, self.model, self.backend)

    def generate(self, ids: list[int], vectors: dict) -> list[int]:
        """Free-running greedy: what a client of the server would get."""
        from serving.engine_iface.runner import greedy_device

        session, out = self._session(), []
        try:
            with self.torch.inference_mode():
                nxt = greedy_device(session.prefill(ids, image_vectors=vectors))
                out.append(nxt)
                while nxt not in self.stop_ids and len(out) < MAX_NEW_TOKENS:
                    nxt = greedy_device(session.decode(nxt))
                    out.append(nxt)
        finally:
            session.free()
        return out

    def teacher_forced(self, ids: list[int], vectors: dict, cont: list[int]) -> list[int]:
        """Feed the reference's tokens; return our top choice at each position."""
        from serving.engine_iface.runner import greedy_device

        if not cont:
            return []
        session, preds = self._session(), []
        try:
            with self.torch.inference_mode():
                preds.append(greedy_device(session.prefill(ids, image_vectors=vectors)))
                for t in cont[:-1]:
                    preds.append(greedy_device(session.decode(int(t))))
        finally:
            session.free()
        return preds


def hf_fp32_margins(args, stashed: dict, refs16: dict) -> dict[str, list[float]]:
    """
    Exact fp32 top-2 margins at every teacher-forced position: the Hugging Face
    model in fp32, given the prompt followed by the fp16 continuation, in one
    forward pass per pair.
    """
    import torch
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        args.weights, dtype=torch.float32).to(args.device).eval()
    out = {}
    for pid, s in stashed.items():
        cont = refs16[pid]["output_ids"]
        if not cont:
            out[pid] = []
            continue
        prompt = s["input_ids"]
        tail = torch.tensor([cont[:-1]], dtype=prompt.dtype)
        ids = torch.cat([prompt, tail], dim=1).to(args.device)
        kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                  "pixel_values": s["pixel_values"].to(args.device, dtype=torch.float32)}
        if s.get("pixel_attention_mask") is not None:
            kwargs["pixel_attention_mask"] = s["pixel_attention_mask"].to(args.device)
        with torch.inference_mode():
            logits = model(**kwargs).logits[0, prompt.shape[1] - 1:].float()
        top = torch.topk(logits, 2, dim=-1).values
        out[pid] = [round(float(x), 5) for x in (top[:, 0] - top[:, 1]).tolist()]
    del model
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #

def run(args) -> int:
    import torch

    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    ref16_file = json.loads(Path(args.reference).read_text())
    if ref16_file.get("dtype") != "fp16":
        raise SystemExit(f"--reference must be the fp16 run, got dtype {ref16_file.get('dtype')}")
    refs16 = {r["pair_id"]: r for r in ref16_file["results"]}
    refs32 = None
    if args.reference_fp32:
        f32 = json.loads(Path(args.reference_fp32).read_text())
        if f32.get("dtype") != "fp32":
            raise SystemExit("--reference-fp32 must be the fp32 run")
        refs32 = {r["pair_id"]: r for r in f32["results"]}

    stash = Path(args.stash)
    stashed = {}
    for pair in pairs:
        path = stash / f"{pair['pair_id']}.pt"
        if not path.exists():
            raise SystemExit(f"missing stash file {path}; run hf_reference.py --dtype fp32 --stash")
        if pair["pair_id"] not in refs16:
            raise SystemExit(f"{pair['pair_id']} is not in {args.reference}")
        stashed[pair["pair_id"]] = torch.load(path, map_location="cpu")

    ours = Ours(args.weights, args.device)
    print(f"ours loaded in {ours.load_seconds}s; profile {ours.profile.name}; "
          f"stop ids {sorted(ours.stop_ids)}; fp16 position ids differ from 0..728 at "
          f"{ours.position_ids_differ} of 729 positions", flush=True)

    keys = {p["pair_id"]: int(p["sha256"][:32], 16) for p in pairs}
    prompts, tiles = {}, []
    for pair in pairs:
        pid = pair["pair_id"]
        ids = stashed[pid]["input_ids"][0].tolist()
        want = [t for t in ids if t != IMAGE_TOKEN_ID]
        if want != refs16[pid]["input_ids_text_only"]:
            raise SystemExit(f"{pid}: stashed input ids are not the reference's input ids")
        prompts[pid] = to_virtual(ids, keys[pid])
        tiles.append(int(stashed[pid]["pixel_values"].shape[1]))
    shas = [p["sha256"] for p in pairs]

    variants = {}
    all_vectors: dict[str, dict[str, torch.Tensor]] = {}
    for variant in VARIANTS:
        vec = all_vectors[variant] = {}
        rows, rows32 = [], []
        for i, pair in enumerate(pairs):
            pid = pair["pair_id"]
            ref = refs16[pid]
            vec[pid] = ours.encode(variant, stashed[pid]["pixel_values"])
            sources = {keys[pid]: vec[pid]}
            out = ours.generate(prompts[pid], sources)
            preds = ours.teacher_forced(prompts[pid], sources, ref["output_ids"])
            div = first_divergence(ref["output_ids"], out)
            if refs32:
                # Faithfulness reading: the same output judged against the fp32
                # reference, whose margins are along its own path and so valid
                # at every teacher-forced position.
                r32 = refs32[pid]
                rows32.append({
                    "pair_id": pid, "ref_output_ids": r32["output_ids"],
                    "our_output_ids": out,
                    "teacher_forced_top1": ours.teacher_forced(
                        prompts[pid], sources, r32["output_ids"]),
                    "fp32_margin": list(r32["top2_margin"]),
                    "match": r32["output_ids"] == out,
                    "first_divergence": first_divergence(r32["output_ids"], out)})
            rows.append({
                "pair_id": pid, "prompt_len": len(prompts[pid]), "n_tiles": tiles[i],
                "ref_output_ids": ref["output_ids"], "our_output_ids": out,
                "teacher_forced_top1": preds,
                "ref_margin": list(ref["top2_margin"]),
                "fp32_margin": fp32_margins_along_reference(
                    ref, refs32.get(pid) if refs32 else None),
                "fp32_margin_source": "reference_fp32.json (valid until the fp32 and fp16 "
                                      "outputs first differ)",
                "match": div is None, "first_divergence": div,
                "ref_fp16_margin_at_divergence":
                    ref["top2_margin"][div]
                    if div is not None and div < len(ref["top2_margin"]) else None,
            })
            print(f"[{variant}] [{i + 1:>2}/{len(pairs)}] {pid} tiles {tiles[i]:>2} "
                  f"prompt {len(prompts[pid]):>4}  "
                  f"{'match' if div is None else f'DIVERGES at {div}'}  teacher-forced "
                  f"{sum(a == b for a, b in zip(preds, ref['output_ids'], strict=True))}"
                  f"/{len(preds)}", flush=True)
        variants[variant] = {"rows": rows, "rows_vs_fp32": rows32}

    # Exact fp32 margins, if asked for and if any variant needs the fallback rule.
    need_fallback = any(not all(r["match"] for r in v["rows"]) for v in variants.values())
    margin_note = "not needed: every output is identical"
    if need_fallback and args.hf_teacher_force:
        del ours.encoders
        exact = hf_fp32_margins(args, stashed, refs16)
        for v in variants.values():
            for r in v["rows"]:
                r["fp32_margin"] = exact[r["pair_id"]]
                r["fp32_margin_source"] = "Hugging Face fp32, teacher-forced on the fp16 output"
        margin_note = "Hugging Face fp32, teacher-forced"
    elif need_fallback:
        margin_note = "reference_fp32.json only; pass --hf-teacher-force for exact margins"
    for name, v in variants.items():
        v["verdict"] = judge(v["rows"])
        v["verdict_vs_fp32"] = judge(v["rows_vs_fp32"]) if v["rows_vs_fp32"] else None
        if v["verdict_vs_fp32"]:
            g = v["verdict_vs_fp32"]
            print(f"{name} vs fp32 reference: {g['identical_outputs']}/{len(pairs)} identical; "
                  f"teacher-forced {g['fallback']['agreed']}/{g['fallback']['positions']}; "
                  f"first tokens {g['fallback']['first_token_matches']}/{len(pairs)}; not "
                  f"near-tie {g['fallback']['disagreements_not_near_tie']}; "
                  f"{'PASS' if g['pass'] else 'FAIL'} ({g['rule_used']})", flush=True)
        f = v["verdict"]["fallback"]
        print(f"{name}: {v['verdict']['identical_outputs']}/{len(pairs)} identical; "
              f"teacher-forced {f['agreed']}/{f['positions']} = {f['agreement']}; "
              f"first tokens {f['first_token_matches']}/{len(pairs)}; disagreements not "
              f"near-tie {f['disagreements_not_near_tie']}; "
              f"{'PASS' if v['verdict']['pass'] else 'FAIL'} ({v['verdict']['rule_used']})",
              flush=True)

    # ---- controls, on the variant that decides the gate -----------------------
    ctl = args.pass_on if args.pass_on in VARIANTS else VARIANTS[0]
    base = {r["pair_id"]: r for r in variants[ctl]["rows"]}
    vec = all_vectors[ctl]
    swapped_rows, shuffled_rows = [], []
    for i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        ref = refs16[pid]
        j = swap_partner(i, tiles, shas)
        if j is not None:
            other = pairs[j]["pair_id"]
            out = ours.generate(prompts[pid], {keys[pid]: vec[other]})
            swapped_rows.append({"pair_id": pid, "image_from": other, "output_ids": out,
                                 "changed": out != base[pid]["our_output_ids"]})
        if tiles[i] > 1:
            per_tile = vec[pid].shape[0] // tiles[i]
            rolled = {keys[pid]: torch.roll(vec[pid], shifts=per_tile, dims=0)}
            out = ours.generate(prompts[pid], rolled)
            shuffled_rows.append({
                "pair_id": pid, "ref_output_ids": ref["output_ids"], "our_output_ids": out,
                "teacher_forced_top1": ours.teacher_forced(prompts[pid], rolled,
                                                           ref["output_ids"]),
                "fp32_margin": base[pid]["fp32_margin"]})
    shuffled_verdict = judge(shuffled_rows)
    controls = {
        "variant": ctl,
        "swapped_image": {
            "pairs_tried": len(swapped_rows),
            "outputs_changed": sum(r["changed"] for r in swapped_rows),
            # A control that could not run has not shown the gate can fail.
            # Not "all": a swapped image can honestly have the same answer
            # (two pictures with no people, asked how many people). V-018.
            "min_changed_fraction": SWAP_MIN_CHANGED,
            "pass": bool(swapped_rows) and (
                sum(r["changed"] for r in swapped_rows) >= SWAP_MIN_CHANGED * len(swapped_rows)),
            "rows": swapped_rows},
        "shuffled_tiles": {
            "pairs_tried": len(shuffled_rows),
            "gate_verdict_on_shuffled": {k: v for k, v in shuffled_verdict.items()
                                         if k != "disagreement_detail"},
            "pass": bool(shuffled_rows) and not shuffled_verdict["pass"]},
    }
    print(f"control, swapped image: {controls['swapped_image']['outputs_changed']}/"
          f"{len(swapped_rows)} outputs changed -> "
          f"{'ok' if controls['swapped_image']['pass'] else 'CONTROL FAILED'}")
    print(f"control, shuffled tiles: gate says "
          f"{'pass' if shuffled_verdict['pass'] else 'fail'} on shuffled vectors -> "
          f"{'ok' if controls['shuffled_tiles']['pass'] else 'CONTROL FAILED'}", flush=True)

    passes = {name: v["verdict"]["pass"] for name, v in variants.items()}
    faithful = {name: bool(v["verdict_vs_fp32"] and v["verdict_vs_fp32"]["pass"])
                for name, v in variants.items()}
    if args.pass_on == "both":
        # Same wiring as Hugging Face (its fp16 position ids, its fp16 output)
        # AND faithful to the model (correct ids, judged against fp32).
        gate = passes["hf_fp16"] and faithful["arange"]
    elif args.pass_on == "either":
        gate = any(passes.values())
    else:
        gate = passes[args.pass_on]
    controls_ok = controls["swapped_image"]["pass"] and controls["shuffled_tiles"]["pass"]
    out = {
        "provenance": provenance(args), "gate": "G2",
        "rule": {"primary": "all outputs token-identical",
                 "fallback": {"first_token_all": True, "min_agreement": MIN_AGREEMENT,
                              "near_tie_margin": NEAR_TIE_MARGIN}},
        "max_new_tokens": MAX_NEW_TOKENS, "pass_on": args.pass_on,
        "fp32_margins": margin_note,
        "position_ids_fp16_differ_from_arange": ours.position_ids_differ,
        "variant_pass": passes, "variant_pass_vs_fp32": faithful, "controls": controls,
        "variants": variants,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())
        if torch.cuda.is_available() else None,
        "pass": bool(gate and controls_ok),
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"G2 {'PASS' if out['pass'] else 'FAIL'} (decided on {args.pass_on}; "
          f"controls {'ok' if controls_ok else 'FAILED'}) -> {path}")
    return 0 if out["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, help="model directory (safetensors, config)")
    ap.add_argument("--stash", required=True,
                    help="directory of <pair_id>.pt files from hf_reference.py --stash")
    ap.add_argument("--reference", required=True, help="reference_fp16.json")
    ap.add_argument("--reference-fp32", help="reference_fp32.json, for near-tie margins")
    ap.add_argument("--hf-teacher-force", action="store_true",
                    help="if exact match fails, load Hugging Face fp32 and compute the exact "
                         "fp32 margin at every teacher-forced position")
    ap.add_argument("--pass-on", choices=(*VARIANTS, "either", "both"), default="both",
                    help="which encoder position-id variant decides the exit status")
    ap.add_argument("--pairs", default=str(ROOT / "bench" / "vlm" / "gate_pairs.json"))
    ap.add_argument("--out", required=True, help="path of the JSON result file")
    ap.add_argument("--device", default="cuda:0")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
