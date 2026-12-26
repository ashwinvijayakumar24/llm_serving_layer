"""
Gate G1: is the hand-written vision encoder the same function as Hugging Face's?

For every gate pair this script takes the EXACT pixel tensor the reference saw
(stashed by `hf_reference.py --dtype fp32 --stash DIR`) and runs it through two
implementations loaded from the same checkpoint:

  * ours:      `serving.model.siglip.encode_images`
  * reference: `model.get_image_features` from `transformers`

and compares the outputs, `(n_tiles, 81, 2048)` vectors, in two number formats.

    fp32   largest absolute difference over all values      must be < 1e-4
    fp16   cosine similarity of each of the n_tiles * 81
           vectors with its reference vector; the smallest   must be > 0.999

It also checks the prompt builder: `serving.multimodal.prompt.build_prompt_ids`
must equal the `input_ids` the Hugging Face processor produced for every pair.

WHY fp16 IS MEASURED TWICE
--------------------------
In `transformers` 5.10 and later, a half-precision reference does not use
position ids 0..728 for a full tile: it rounds patch coordinates to fp16 before
bucketing them and ends up with repeated ids (see `serving/model/siglip.py`).
So "ours in fp16 against the reference in fp16" has two readings:

  * `same_ids`:  ours is given the ids the reference actually used (captured
                 with a hook during its forward pass). This isolates OUR CODE:
                 same weights, same pixels, same ids, same number format. It is
                 the reading the pass rule uses.
  * `arange`:    ours uses 0..728, the ids the fp32 model uses. This is what a
                 serving path would do by default. It is recorded, with its own
                 verdict, because the model gate (G2) compares generated tokens
                 against the fp16 reference and inherits whatever gap this
                 shows.

Both fp16 results are also compared with the fp32 reference, which says which
of the two is closer to the model as trained.

    python scripts/vlm/g1_encoder_gate.py --weights W --stash STASH \\
        --out results/vlm/m2/GPU/g1_encoder.json

Exit status 0 means the gate passed.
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

from serving.model import siglip  # noqa: E402
from serving.multimodal import prompt as mm_prompt  # noqa: E402
from serving.multimodal.tiles import tile_grid  # noqa: E402

FP32_MAX_ABS_DIFF = 1e-4
FP16_MIN_COSINE = 0.999
STASH_HASH = 0x5EED5EED5EED5EED5EED5EED5EED5EED
"""Any 128-bit value; used only to check the virtual-id form round-trips."""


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
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for mod in ("torch", "torchvision", "transformers", "tokenizers", "safetensors"):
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


def load_vision_weights(weights_dir: str, device: str) -> dict:
    """
    The encoder and connector tensors, fp32, straight from the safetensors
    files. Kept local to this script so the gate does not depend on the serving
    loader it may later be used to check.
    """
    from safetensors import safe_open

    prefixes = (siglip.VISION_PREFIX + ".", "model.connector.")
    out = {}
    for path in sorted(Path(weights_dir).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 - safe_open is not a dict
                if name.startswith(prefixes):
                    out[name] = f.get_tensor(name).to(device)
    if siglip.CONNECTOR_WEIGHT not in out:
        raise SystemExit(f"no vision tensors found in {weights_dir}")
    return out


def check_names(weights: dict, config) -> None:
    """The checkpoint must hold exactly the tensors the encoder reads: no more, no fewer."""
    want, have = set(siglip.vision_weight_names(config)), set(weights)
    if want != have:
        raise SystemExit(f"vision tensor names differ: missing {sorted(want - have)[:3]}, "
                         f"unexpected {sorted(have - want)[:3]}")


class Reference:
    """The Hugging Face model, plus a hook that records the position ids it used."""

    def __init__(self, weights_dir: str, device: str):
        import torch
        from transformers import AutoModelForImageTextToText

        self.torch = torch
        self.device = device
        self.model = AutoModelForImageTextToText.from_pretrained(
            weights_dir, dtype=torch.float32).to(device).eval()
        self.position_ids = None
        emb = self.model.model.vision_model.embeddings.position_embedding
        emb.register_forward_hook(self._record)

    def _record(self, _module, args, _output):
        self.position_ids = args[0].detach().clone()

    def half(self):
        self.model = self.model.to(self.torch.float16)

    def features(self, pixel_values, pixel_attention_mask):
        """`pixel_values` is `(1, n_tiles, 3, 384, 384)`. Returns `(n_tiles, 81, 2048)`."""
        torch = self.torch
        dtype = next(self.model.parameters()).dtype
        kwargs = {"pixel_values": pixel_values.to(self.device, dtype=dtype)}
        if pixel_attention_mask is not None:
            kwargs["pixel_attention_mask"] = pixel_attention_mask.to(self.device)
        self.position_ids = None
        with torch.inference_mode():
            out = self.model.get_image_features(**kwargs)
        # Older releases return the tensor; newer ones wrap it in an output object.
        feats = out if torch.is_tensor(out) else out.pooler_output
        return feats, self.position_ids


def min_cosine(a, b) -> float:
    """Smallest cosine similarity between matching vectors, computed in fp64."""
    import torch

    return float(torch.nn.functional.cosine_similarity(
        a.double().flatten(0, 1), b.double().flatten(0, 1), dim=-1).min())


def first_difference(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check_prompt(pair: dict, hf_ids: list[int], tokenizer) -> dict:
    question_ids = tokenizer.encode(pair["question"], add_special_tokens=False).ids
    grid = tile_grid(pair["height"], pair["width"])
    ours = mm_prompt.build_prompt_ids(question_ids, grid)
    virtual = mm_prompt.build_prompt_virtual_ids(question_ids, grid, STASH_HASH)
    return {
        "grid": [grid.rows, grid.cols],
        "prompt_len_ours": len(ours), "prompt_len_hf": len(hf_ids),
        "equal": ours == hf_ids,
        "first_difference": first_difference(ours, hf_ids),
        "virtual_form_round_trips": mm_prompt.real_ids(virtual) == hf_ids,
    }


def run(args) -> int:
    import torch
    from tokenizers import Tokenizer

    device = args.device
    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    stash = Path(args.stash)
    tokenizer = Tokenizer.from_file(str(Path(args.weights) / "tokenizer.json"))

    stashed = {}
    for pair in pairs:
        path = stash / f"{pair['pair_id']}.pt"
        if not path.exists():
            raise SystemExit(f"missing stash file {path}; run hf_reference.py --dtype fp32 --stash")
        stashed[pair["pair_id"]] = torch.load(path, map_location="cpu")

    rows = {p["pair_id"]: {"pair_id": p["pair_id"], "file_name": p["file_name"]} for p in pairs}
    for pair in pairs:
        hf_ids = stashed[pair["pair_id"]]["input_ids"][0].tolist()
        rows[pair["pair_id"]]["prompt"] = check_prompt(pair, hf_ids, tokenizer)

    w32 = load_vision_weights(args.weights, device)
    ref = Reference(args.weights, device)
    # Sizes come from the tensor shapes; the head count and the LayerNorm
    # epsilon are not in any shape, so they come from the reference's config.
    vc = ref.model.config.vision_config
    cfg = siglip.config_from_weights(w32, n_heads=vc.num_attention_heads, eps=vc.layer_norm_eps)
    check_names(w32, cfg)
    print(f"vision config {cfg}")
    arange = torch.arange(cfg.n_patches)

    # ---- fp32: ours against the reference, and keep the reference for later.
    ref32 = {}
    for pair in pairs:
        pid = pair["pair_id"]
        s = stashed[pid]
        tiles = s["pixel_values"][0]
        want, ids = ref.features(s["pixel_values"], s.get("pixel_attention_mask"))
        got = siglip.encode_images(w32, tiles.to(device), config=cfg)
        if got.shape != want.shape:
            raise SystemExit(f"{pid}: shape {tuple(got.shape)} vs reference {tuple(want.shape)}")
        diff = (got - want).abs().max().item()
        ref32[pid] = want.cpu()
        rows[pid]["n_tiles"] = int(tiles.shape[0])
        rows[pid]["fp32"] = {
            "max_abs_diff": diff,
            "reference_max_abs": want.abs().max().item(),
            "min_cosine": min_cosine(got, want),
            "reference_position_ids_are_arange": bool((ids.cpu() == arange).all()),
            "pass": diff < FP32_MAX_ABS_DIFF,
        }
        print(f"fp32 {pid} tiles {tiles.shape[0]:>2} max abs diff {diff:.3e} "
              f"{'ok' if diff < FP32_MAX_ABS_DIFF else 'FAIL'}")

    # ---- fp16: both sides converted from the same fp32 weights.
    ref.half()
    w16 = {k: v.to(torch.float16) for k, v in w32.items()}
    del w32
    emulated = siglip.hf_position_ids(torch.float16, cfg.side)
    for pair in pairs:
        pid = pair["pair_id"]
        s = stashed[pid]
        tiles = s["pixel_values"][0].to(device)
        want, ids = ref.features(s["pixel_values"], s.get("pixel_attention_mask"))
        ref_ids = ids[0].cpu()
        same = siglip.encode_images(w16, tiles, config=cfg, position_ids=ref_ids)
        plain = siglip.encode_images(w16, tiles, config=cfg)
        cos_same, cos_plain = min_cosine(same, want), min_cosine(plain, want)
        rows[pid]["fp16"] = {
            "reference_position_ids_differ_from_arange": int((ref_ids != arange).sum()),
            "reference_position_ids_same_for_every_tile": bool((ids.cpu() == ref_ids).all()),
            "hf_position_ids_emulation_matches": bool((ref_ids == emulated).all()),
            "ours_finite": bool(torch.isfinite(same).all() and torch.isfinite(plain).all()),
            "reference_finite": bool(torch.isfinite(want).all()),
            "same_ids": {"min_cosine": cos_same, "pass": cos_same > FP16_MIN_COSINE,
                         "max_abs_diff": (same - want).abs().max().item()},
            "arange": {"min_cosine": cos_plain, "pass": cos_plain > FP16_MIN_COSINE,
                       "max_abs_diff": (plain - want).abs().max().item()},
            # Context: how far each fp16 result is from the fp32 reference.
            "min_cosine_vs_fp32_reference": {
                "reference_fp16": min_cosine(want.cpu(), ref32[pid]),
                "ours_fp16_same_ids": min_cosine(same.cpu(), ref32[pid]),
                "ours_fp16_arange": min_cosine(plain.cpu(), ref32[pid]),
            },
        }
        print(f"fp16 {pid} min cosine same-ids {cos_same:.6f} arange {cos_plain:.6f} "
              f"(reference ids differ from 0..728 at "
              f"{rows[pid]['fp16']['reference_position_ids_differ_from_arange']} positions)")

    results = [rows[p["pair_id"]] for p in pairs]
    verdict = {
        "prompt_ids_equal": all(r["prompt"]["equal"] and r["prompt"]["virtual_form_round_trips"]
                                for r in results),
        "fp32": all(r["fp32"]["pass"] for r in results),
        "fp16_same_ids": all(r["fp16"]["same_ids"]["pass"] for r in results),
        "fp16_arange": all(r["fp16"]["arange"]["pass"] for r in results),
    }
    passed = verdict["prompt_ids_equal"] and verdict["fp32"] and verdict["fp16_same_ids"]
    out = {
        "gate": "G1", "passed": passed, "verdict": verdict,
        "vision_config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "rule": {"fp32_max_abs_diff_below": FP32_MAX_ABS_DIFF,
                 "fp16_min_cosine_above": FP16_MIN_COSINE,
                 "fp16_reading_used_for_pass": "same_ids"},
        "summary": {
            "pairs": len(results),
            "fp32_worst_max_abs_diff": max(r["fp32"]["max_abs_diff"] for r in results),
            "fp16_same_ids_worst_min_cosine":
                min(r["fp16"]["same_ids"]["min_cosine"] for r in results),
            "fp16_arange_worst_min_cosine":
                min(r["fp16"]["arange"]["min_cosine"] for r in results),
            "reference_fp16_uses_arange_position_ids": all(
                r["fp16"]["reference_position_ids_differ_from_arange"] == 0 for r in results),
            "hf_position_ids_emulation_matches": all(
                r["fp16"]["hf_position_ids_emulation_matches"] for r in results),
        },
        "provenance": provenance(args),
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device != "cpu" else None,
        "results": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\nverdict {verdict}\nG1 {'PASSED' if passed else 'FAILED'} -> {path}")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, help="model directory (safetensors, tokenizer)")
    ap.add_argument("--stash", required=True,
                    help="directory of <pair_id>.pt files from hf_reference.py --stash")
    ap.add_argument("--pairs", default=str(ROOT / "bench" / "vlm" / "gate_pairs.json"))
    ap.add_argument("--out", required=True, help="path of the JSON result file")
    ap.add_argument("--device", default="cuda")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
