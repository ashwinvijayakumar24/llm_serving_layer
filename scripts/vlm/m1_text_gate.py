"""
M1 gate: the language half of SmolVLM2, text only, through the serving path,
against Hugging Face `generate` on the same token ids.

WHAT IT PROVES
--------------
Before any image work, four things about the checkpoint have to be right, and
each one fails as fluent-looking wrong text rather than as an error:

  the `model.text_model.` name prefix     (serving/model/profile.py)
  the head counts config.json omits       (32 heads, 32 KV heads: no GQA)
  the untied output head                  (`lm_head.weight`, never the embeddings)
  RoPE base 130,000 and fp32 -> fp16      (the vendored attention never ran these)

Eight fixed text prompts, greedy, 64 new tokens. Both sides get the SAME input
ids, so the tokenizer and the chat template cannot be the difference.

READING THE RESULT
------------------
  match              our greedy ids equal the reference's, token for token.
  first_divergence   index of the first differing token, null if none.
  ref_margin_at_divergence
                     the reference's top-1 minus top-2 logit at that step. A
                     margin near zero is a rounding flip; a large one is a bug.
  teacher_forced     our top-1 at every position when fed the REFERENCE's
                     tokens, so one flip cannot cascade. `agree` out of `len`.

The gate passes when all eight match. `--dtype` is the Hugging Face reference's
number format; our stack always runs fp16 (the vendored engine components cast
with `.half()`). fp16 is the gate. fp32 is a diagnostic: it supplies cleaner
margins when an fp16-against-fp16 run diverges.

    python scripts/vlm/m1_text_gate.py --weights W --out results/vlm/m1/GPU
    python scripts/vlm/m1_text_gate.py --weights W --out results/vlm/m1/GPU --dtype fp32
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path[:0] = [str(ROOT), str(ROOT / "vendor" / "llm_inference_engine")]

MAX_NEW_TOKENS = 64
BLOCK = 16
NUM_BLOCKS = 256                    # 4,096 token slots; one short sequence at a time
DTYPES = ("fp16", "fp32", "bf16")

# Fixed, text only. Mixed on purpose: prose, code, a list, a short factual
# answer (stops early, so the stop id is exercised) and digits.
PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is the capital of Australia?",
    "List five prime numbers greater than 100.",
    "Translate 'the weather is nice today' into French.",
    "Summarize the causes of the French Revolution in three sentences.",
    "What is 17 multiplied by 23? Answer with the number only.",
    "Give a haiku about mountains.",
]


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
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for mod in ("torch", "transformers", "tokenizers", "safetensors"):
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


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def build_prompt_ids(weights) -> tuple[list[list[int]], list[str], dict]:
    """Chat template as TEXT, then tokenized; the ids go to both sides unchanged."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(weights)
    tok = proc.tokenizer
    texts, ids = [], []
    for p in PROMPTS:
        messages = [{"role": "user", "content": [{"type": "text", "text": p}]}]
        text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if not isinstance(text, str):
            raise TypeError(f"apply_chat_template(tokenize=False) returned {type(text).__name__}")
        # The template already writes the start token; adding specials again
        # would double it.
        enc = tok(text, add_special_tokens=False)["input_ids"]
        texts.append(text)
        ids.append([int(t) for t in enc])
    desc = {"processor_class": type(proc).__name__, "tokenizer_class": type(tok).__name__,
            "add_special_tokens": False, "eos_token_id": tok.eos_token_id,
            "bos_token_id": tok.bos_token_id}
    return ids, texts, desc


def run_reference(args, prompt_ids: list[list[int]]) -> dict:
    """Hugging Face greedy `generate` per prompt: output ids and top-2 margins."""
    import torch
    from transformers import AutoModelForImageTextToText

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(args.weights, dtype=dtype)
    model = model.to("cuda").eval()
    load_s = time.perf_counter() - t0
    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    print(f"reference loaded {args.dtype} in {load_s:.1f}s; parameter dtypes {param_dtypes}; "
          f"generation eos {gen_eos}", flush=True)

    rows = []
    for ids in prompt_ids:
        inp = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                                 do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                 output_logits=True, return_dict_in_generate=True)
        out_ids = gen.sequences[0, len(ids):].tolist()
        margins = []
        for step_logits in gen.logits:
            top = torch.topk(step_logits[0].float(), 2)
            margins.append(round(float(top.values[0] - top.values[1]), 5))
        rows.append({"output_ids": [int(t) for t in out_ids], "top2_margin": margins})

    info = {"load_seconds": round(load_s, 2), "parameter_dtypes": param_dtypes,
            "generation_eos_token_id": gen_eos,
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())}
    del model, gen, inp
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {"info": info, "rows": rows}


def run_ours(args, prompt_ids: list[list[int]], ref_rows: list[dict]) -> dict:
    """The serving path: profile-aware loader, LlamaServing, paged KV, greedy."""
    import torch

    from serving.backends.paged_torch import PagedTorchBackend
    from serving.engine_iface.runner import PagedSession, greedy_device
    from serving.memory.allocator import BlockAllocator
    from serving.model.llama import LlamaServing
    from serving.model.loader import load_config, load_llama_weights
    from serving.model.profile import profile_of

    dev = "cuda:0"
    cfg = load_config(args.weights)
    profile = profile_of(cfg)
    t0 = time.perf_counter()
    weights = load_llama_weights(args.weights, cfg, device=dev, dtype=torch.float16)
    model = LlamaServing(weights, cfg, device=dev)
    load_s = time.perf_counter() - t0
    head, emb = weights["lm_head.weight"], weights["model.embed_tokens.weight"]
    head_is_own = head.data_ptr() != emb.data_ptr()
    head_differs = bool((head != emb).any()) if head.shape == emb.shape else True
    print(f"ours loaded in {load_s:.1f}s; profile {profile.name}; "
          f"heads {cfg['num_attention_heads']}/{cfg['num_key_value_heads']}; "
          f"rope_theta {cfg['rope_theta']}; own head {head_is_own}", flush=True)

    backend = PagedTorchBackend(
        num_layers=cfg["num_hidden_layers"], num_blocks=NUM_BLOCKS, block_size=BLOCK,
        n_kv_heads=cfg["num_key_value_heads"], n_heads=cfg["num_attention_heads"],
        head_dim=cfg["head_dim"], device=dev)
    alloc = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK)
    stop_ids = model.stop_ids

    rows = []
    for ids, ref in zip(prompt_ids, ref_rows, strict=True):
        # Free-running greedy: what a client of the server would get.
        session = PagedSession(alloc, model, backend)
        out: list[int] = []
        try:
            with torch.inference_mode():
                nxt = greedy_device(session.prefill(ids))
                out.append(nxt)
                while nxt not in stop_ids and len(out) < MAX_NEW_TOKENS:
                    nxt = greedy_device(session.decode(nxt))
                    out.append(nxt)
        finally:
            session.free()

        # Teacher-forced: feed the reference's tokens, record our top-1.
        cont = ref["output_ids"]
        preds: list[int] = []
        if cont:
            session = PagedSession(alloc, model, backend)
            try:
                with torch.inference_mode():
                    preds.append(greedy_device(session.prefill(ids)))
                    for t in cont[:-1]:
                        preds.append(greedy_device(session.decode(int(t))))
            finally:
                session.free()
        rows.append({"output_ids": out, "teacher_forced_top1": preds})

    info = {"load_seconds": round(load_s, 2), "profile": profile.name,
            "stop_ids": sorted(stop_ids), "dtype": "fp16",
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"], "rope_theta": cfg["rope_theta"],
            "num_hidden_layers": cfg["num_hidden_layers"], "vocab_size": cfg["vocab_size"],
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "lm_head_own_storage": head_is_own, "lm_head_differs_from_embeddings": head_differs,
            "weight_bytes": model.weight_bytes(),
            "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())}
    return {"info": info, "rows": rows}


def compare(prompt_ids, texts, ref, ours, decode) -> tuple[list[dict], dict]:
    results = []
    for i, (ids, text, r, o) in enumerate(
            zip(prompt_ids, texts, ref["rows"], ours["rows"], strict=True)):
        r_ids, o_ids = r["output_ids"], o["output_ids"]
        div = first_divergence(r_ids, o_ids)
        margins, preds = r["top2_margin"], o["teacher_forced_top1"]
        agree = sum(int(a == b) for a, b in zip(preds, r_ids, strict=True))
        tf_first = next((j for j, (a, b) in enumerate(zip(preds, r_ids, strict=True))
                         if a != b), None)
        results.append({
            "index": i, "prompt": PROMPTS[i], "prompt_text": text,
            "prompt_len": len(ids), "input_ids": ids,
            "ref_output_ids": r_ids, "our_output_ids": o_ids,
            "ref_output_text": decode(r_ids), "our_output_text": decode(o_ids),
            "match": div is None,
            "first_divergence": div,
            "ref_margin_at_divergence":
                margins[div] if div is not None and div < len(margins) else None,
            "ref_min_margin": min(margins) if margins else None,
            "first_token_match": bool(r_ids) and bool(o_ids) and r_ids[0] == o_ids[0],
            "teacher_forced": {
                "len": len(r_ids), "agree": agree, "first_disagreement": tf_first,
                "ref_margin_at_first_disagreement":
                    margins[tf_first] if tf_first is not None and tf_first < len(margins)
                    else None},
        })
        verdict = "match" if div is None else (
            f"DIVERGES at {div} (reference margin "
            f"{results[-1]['ref_margin_at_divergence']})")
        print(f"[{i + 1}/{len(prompt_ids)}] prompt {len(ids):>3} ref {len(r_ids):>2} "
              f"ours {len(o_ids):>2} teacher-forced {agree}/{len(r_ids)}  {verdict} "
              f":: {results[-1]['our_output_text'][:60]!r}", flush=True)

    positions = sum(x["teacher_forced"]["len"] for x in results)
    agreed = sum(x["teacher_forced"]["agree"] for x in results)
    summary = {
        "prompts": len(results),
        "matches": sum(x["match"] for x in results),
        "first_token_matches": sum(x["first_token_match"] for x in results),
        "teacher_forced_positions": positions,
        "teacher_forced_agreement": round(agreed / positions, 6) if positions else None,
    }
    return results, summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True, help="directory for m1_text_gate_<dtype>.json")
    ap.add_argument("--dtype", choices=DTYPES, default="fp16",
                    help="number format of the Hugging Face reference; ours is always fp16")
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("m1_text_gate needs a GPU: the vendored attention path casts to fp16")
        return 2

    prompt_ids, texts, tok_desc = build_prompt_ids(args.weights)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.weights)

    def decode(ids):
        return tok.decode(list(ids), skip_special_tokens=True)

    ref = run_reference(args, prompt_ids)
    ours = run_ours(args, prompt_ids, ref["rows"])
    results, summary = compare(prompt_ids, texts, ref, ours, decode)

    passed = summary["matches"] == summary["prompts"]
    out = {"gate": "m1_text", "pass": passed, "reference_dtype": args.dtype,
           # Only the fp16 reference is the milestone's gate; the others are context.
           "is_gate_dtype": args.dtype == "fp16",
           "max_new_tokens": MAX_NEW_TOKENS, "provenance": provenance(args),
           "tokenizer": tok_desc, "reference": ref["info"], "ours": ours["info"],
           "summary": summary, "results": results}
    path = Path(args.out) / f"m1_text_gate_{args.dtype}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\n{summary['matches']}/{summary['prompts']} identical, "
          f"{summary['first_token_matches']}/{summary['prompts']} first tokens match, "
          f"teacher-forced agreement {summary['teacher_forced_agreement']} "
          f"over {summary['teacher_forced_positions']} positions")
    print(f"{'PASS' if passed else 'FAIL'} -> {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
