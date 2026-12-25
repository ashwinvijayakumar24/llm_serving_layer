"""
The Hugging Face reference for SmolVLM2: what the model outputs when run the
way its authors run it. Every later correctness gate compares against the files
this script writes.

Three modes:

  --processor-only   No model, no GPU. Runs the real image processor and
                     tokenizer on synthetic images of several sizes and checks
                     the prompt length against serving/multimodal/tiles.py.
                     Settles "is our tile arithmetic the processor's?" before
                     anything else is built on it.

  (default)          Loads the model in ONE number format (--dtype) and greedy-
                     decodes every pair in bench/vlm/gate_pairs.json. Writes
                     reference_<dtype>.json: input ids, output ids, text, and
                     the top-2 logit margin at every step.

  --summarize        Reads the per-dtype files in --out and writes
                     reference_summary.json: how often fp16 and bf16 agree
                     with fp32, token by token.

WHY THREE NUMBER FORMATS
------------------------
The checkpoint is stored in fp32. The model card loads it as bf16. Our stack
runs fp16. The gate that matters compares our fp16 against Hugging Face fp16,
so the only difference left is our code. fp32 is the ground truth both are
approximations of, and it supplies the logit margins that say whether a
disagreement is a near-tie (harmless) or a real divergence (a bug). bf16 is
recorded as context: it shows how far number format alone moves the output.

WHY THE TOP-2 MARGIN IS SAVED
-----------------------------
Greedy decoding picks the largest logit. When the top two are 0.01 apart, fp16
rounding can flip the choice and every later token changes with it. That is not
a bug, and without the margin it is indistinguishable from one.

    python scripts/vlm/hf_reference.py --weights W --processor-only --out results/vlm/m0
    python scripts/vlm/hf_reference.py --weights W --images D --dtype fp16 --out results/vlm/m0/GPU
    python scripts/vlm/hf_reference.py --summarize --out results/vlm/m0/GPU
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

from serving.multimodal.tiles import expansion_length, tile_grid  # noqa: E402

IMAGE_TOKEN_ID = 49190
MAX_NEW_TOKENS = 64
DTYPES = ("fp32", "fp16", "bf16")

# (width, height) for --processor-only. Chosen to hit every grid shape the
# default settings can produce, plus the sizes COCO is made of.
PROBE_SIZES = [
    (384, 384), (512, 384), (640, 480), (640, 427), (640, 426), (500, 375),
    (480, 640), (427, 640), (1024, 768), (1536, 1536), (640, 320), (2000, 500),
    (500, 2000), (1920, 1080), (333, 500),
]
PROBE_EDGES = [384, 768, 1152, 1536]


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
        "weights": str(args.weights) if args.weights else None,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for mod in ("torch", "torchvision", "transformers", "tokenizers", "PIL"):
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


def load_processor(weights):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(weights)
    ip = proc.image_processor
    desc = {
        "processor_class": type(proc).__name__,
        "image_processor_class": type(ip).__name__,
        "tokenizer_class": type(proc.tokenizer).__name__,
        "size": getattr(ip, "size", None),
        "max_image_size": getattr(ip, "max_image_size", None),
        "do_image_splitting": getattr(ip, "do_image_splitting", None),
        "resample": str(getattr(ip, "resample", None)),
        "image_mean": getattr(ip, "image_mean", None),
        "image_std": getattr(ip, "image_std", None),
    }
    return proc, json.loads(json.dumps(desc, default=str))


def render_prompt(proc, question: str) -> str:
    """The chat template as text, with one `<image>` where the picture goes."""
    messages = [{"role": "user",
                 "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def encode(proc, image, question: str, **image_kwargs):
    return proc(text=render_prompt(proc, question), images=[image],
                return_tensors="pt", **image_kwargs)


# --------------------------------------------------------------------------- #
# --processor-only
# --------------------------------------------------------------------------- #

def processor_only(args) -> int:
    from PIL import Image

    proc, desc = load_processor(args.weights)
    question = "Can you describe this image?"
    text_only = len(proc.tokenizer(render_prompt(proc, question).replace("<image>", ""),
                                   add_special_tokens=False)["input_ids"])
    rows, mismatches = [], 0
    for edge in PROBE_EDGES:
        for w, h in PROBE_SIZES:
            img = Image.new("RGB", (w, h), (120, 90, 60))
            kw = {} if edge == 1536 else {"size": {"longest_edge": edge}}
            try:
                enc = encode(proc, img, question, **kw)
            except Exception as e:  # noqa: BLE001 - a size override the processor rejects
                rows.append({"width": w, "height": h, "longest_edge": edge,
                             "error": f"{type(e).__name__}: {e}"})
                mismatches += 1
                continue
            ids = enc["input_ids"][0].tolist()
            g = tile_grid(h, w, longest_edge=edge)
            got_img = ids.count(IMAGE_TOKEN_ID)
            got_tiles = int(enc["pixel_values"].shape[1])
            row = {
                "width": w, "height": h, "longest_edge": edge,
                "predicted": {"rows": g.rows, "cols": g.cols, "tiles": g.n_tiles,
                              "image_tokens": g.image_tokens,
                              "prompt_len": text_only + expansion_length(g)},
                "actual": {"tiles": got_tiles, "image_tokens": got_img, "prompt_len": len(ids),
                           "pixel_values_shape": list(enc["pixel_values"].shape)},
            }
            row["match"] = (got_img == g.image_tokens and got_tiles == g.n_tiles
                            and len(ids) == row["predicted"]["prompt_len"])
            mismatches += not row["match"]
            rows.append(row)
            verdict = "ok" if row["match"] else f"MISMATCH {row['predicted']}"
            print(f"{w:>5}x{h:<5} edge {edge:>4}  tiles {got_tiles:>2}  "
                  f"image tokens {got_img:>5}  prompt {len(ids):>5}  {verdict}")

    # The example the plan quotes: 640x480, default settings, this question.
    example = next(r for r in rows
                   if (r["width"], r["height"], r["longest_edge"]) == (640, 480, 1536))
    out = {"provenance": provenance(args), "processor": desc, "question": question,
           "text_only_prompt_len": text_only, "n": len(rows), "mismatches": mismatches,
           "example_640x480_prompt_len": example.get("actual", {}).get("prompt_len"),
           "rows": rows}
    path = Path(args.out) / "processor_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\n{len(rows) - mismatches}/{len(rows)} match -> {path}")
    return 1 if mismatches else 0


# --------------------------------------------------------------------------- #
# reference generation
# --------------------------------------------------------------------------- #

def run_reference(args) -> int:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    proc, desc = load_processor(args.weights)

    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(args.weights, dtype=dtype)
    model = model.to("cuda").eval()
    load_s = time.perf_counter() - t0
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    print(f"loaded {args.dtype} in {load_s:.1f}s; parameter dtypes {param_dtypes}")

    stash = Path(args.stash) if args.stash else None
    if stash:
        stash.mkdir(parents=True, exist_ok=True)

    results = []
    for i, pair in enumerate(pairs):
        image = Image.open(Path(args.images) / pair["file_name"]).convert("RGB")
        enc = encode(proc, image, pair["question"])
        ids = enc["input_ids"][0].tolist()
        g = tile_grid(image.height, image.width)

        # The exact tensors the model saw, in fp32, for the encoder gate (G1)
        # and the model gate (G2). Not committed: about 23 MB per image.
        if stash and args.dtype == "fp32":
            torch.save({"pair_id": pair["pair_id"], "input_ids": enc["input_ids"],
                        "pixel_values": enc["pixel_values"],
                        "pixel_attention_mask": enc.get("pixel_attention_mask")},
                       stash / f"{pair['pair_id']}.pt")

        inputs = {k: (v.to("cuda", dtype=dtype) if v.is_floating_point() else v.to("cuda"))
                  for k, v in enc.items()}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                 output_logits=True, return_dict_in_generate=True)
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0

        out_ids = gen.sequences[0, len(ids):].tolist()
        margins, runner_up = [], []
        for step_logits in gen.logits:
            top = torch.topk(step_logits[0].float(), 2)
            margins.append(round(float(top.values[0] - top.values[1]), 5))
            runner_up.append(int(top.indices[1]))

        results.append({
            "pair_id": pair["pair_id"], "file_name": pair["file_name"],
            "question": pair["question"], "width": image.width, "height": image.height,
            "grid_predicted": [g.rows, g.cols],
            "n_tiles": int(enc["pixel_values"].shape[1]),
            "prompt_len": len(ids), "image_tokens": ids.count(IMAGE_TOKEN_ID),
            "image_tokens_predicted": g.image_tokens,
            "input_ids_text_only": [t for t in ids if t != IMAGE_TOKEN_ID],
            "output_ids": out_ids,
            "output_text": proc.tokenizer.decode(out_ids, skip_special_tokens=True),
            "top2_margin": margins, "runner_up_ids": runner_up,
            "min_margin": min(margins) if margins else None,
            "generate_seconds": round(gen_s, 4),
        })
        print(f"[{i + 1:>2}/{len(pairs)}] {pair['pair_id']} {image.width}x{image.height} "
              f"prompt {len(ids)} out {len(out_ids)} min margin {results[-1]['min_margin']} "
              f"{gen_s:.2f}s :: {results[-1]['output_text'][:70]!r}")

    out = {"provenance": provenance(args), "dtype": args.dtype, "processor": desc,
           "parameter_dtypes": param_dtypes, "max_new_tokens": MAX_NEW_TOKENS,
           "load_seconds": round(load_s, 2),
           "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
           "token_count_mismatches": sum(r["image_tokens"] != r["image_tokens_predicted"]
                                         for r in results),
           "results": results}
    path = Path(args.out) / f"reference_{args.dtype}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")
    return 0


# --------------------------------------------------------------------------- #
# --summarize
# --------------------------------------------------------------------------- #

def _first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def summarize(args) -> int:
    out_dir = Path(args.out)
    runs = {d: json.loads((out_dir / f"reference_{d}.json").read_text())
            for d in DTYPES if (out_dir / f"reference_{d}.json").exists()}
    if "fp32" not in runs:
        print("no reference_fp32.json; nothing to compare against")
        return 1
    base = {r["pair_id"]: r for r in runs["fp32"]["results"]}
    summary = {"baseline": "fp32", "comparisons": {}}
    for d, run in runs.items():
        if d == "fp32":
            continue
        rows, identical, first_tok = [], 0, 0
        for r in run["results"]:
            b = base[r["pair_id"]]
            div = _first_divergence(b["output_ids"], r["output_ids"])
            identical += div is None
            first_tok += bool(r["output_ids"]) and r["output_ids"][0] == b["output_ids"][0]
            rows.append({"pair_id": r["pair_id"], "first_divergence": div,
                         # How close the fp32 decision was at the step that flipped.
                         "fp32_margin_at_divergence":
                             (b["top2_margin"][div] if div is not None
                              and div < len(b["top2_margin"]) else None)})
        summary["comparisons"][f"{d}_vs_fp32"] = {
            "pairs": len(rows), "identical_outputs": identical,
            "first_token_matches": first_tok, "per_pair": rows}
        print(f"{d} vs fp32: {identical}/{len(rows)} identical, "
              f"{first_tok}/{len(rows)} first tokens match")
        for row in rows:
            if row["first_divergence"] is not None:
                print(f"   {row['pair_id']}: diverges at step {row['first_divergence']}, "
                      f"fp32 margin there {row['fp32_margin_at_divergence']}")
    (out_dir / "reference_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out_dir / 'reference_summary.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights")
    ap.add_argument("--images", help="directory holding the COCO val2017 JPEG files")
    ap.add_argument("--pairs", default=str(ROOT / "bench" / "vlm" / "gate_pairs.json"))
    ap.add_argument("--dtype", choices=DTYPES, default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stash", help="directory for the exact input tensors (not committed)")
    ap.add_argument("--processor-only", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize(args)
    if not args.weights:
        ap.error("--weights is required")
    if args.processor_only:
        return processor_only(args)
    if not args.images:
        ap.error("--images is required")
    return run_reference(args)


if __name__ == "__main__":
    raise SystemExit(main())
