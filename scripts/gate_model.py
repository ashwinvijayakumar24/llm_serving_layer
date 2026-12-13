"""
GPU gate for the serving-side model (Phases 0.3 and 1A).

Three checks, each written to one JSON artifact under --out:

  engine-parity  (tp=1)  LlamaServing vs the engine's LlamaModelGPU on the same
                         weights and the same paged batches. Must be bit-identical
                         logits — the claim the server switch rests on.
  hf-parity      (tp=1)  Teacher-forced top-1 agreement with HF transformers on
                         the HF greedy continuation. Teacher forcing means one
                         early disagreement cannot cascade, so the number is a
                         per-position agreement rate, not a "first divergence".
  tp             (tp>1)  Run under torchrun. Greedy tokens on every prompt vs
                         the tp=1 tokens saved by an earlier run, plus decode
                         step latency at batch 1 and batch 16.

    python scripts/gate_model.py --weights W --mode engine-parity --out results/p03
    python scripts/gate_model.py --weights W --mode hf-parity     --out results/p03
    torchrun --nproc-per-node 2 scripts/gate_model.py --weights W --mode tp --out results/p1a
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

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor" / "llm_inference_engine")]

from serving.engine_iface.batch import (  # noqa: E402
    ScheduledSeq,
    build_batch_meta,
    build_token_tensor,
)
from serving.memory.allocator import BlockAllocator  # noqa: E402
from serving.memory.block_table import SequenceBlocks  # noqa: E402
from serving.model.llama import LlamaServing  # noqa: E402
from serving.model.loader import load_config, load_llama_weights  # noqa: E402
from serving.parallel.context import ParallelContext  # noqa: E402

PROMPTS = [
    "Explain how a paged KV cache avoids memory fragmentation.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Summarize the causes of the French Revolution in three sentences.",
    "List five prime numbers greater than 100.",
    "Translate 'the weather is nice today' into French and Spanish.",
    "Why does tensor parallelism need an all-reduce after the row-parallel layer?",
    "Give a haiku about GPUs.",
]
BLOCK = 16


def provenance(args) -> dict:
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return None

    dev = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "git_sha": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_qos": os.environ.get("SLURM_JOB_QOS"),
        "node": platform.node(),
        "gpu": dev.name if dev else None,
        "gpu_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "weights": str(args.weights),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def tokenize(weights) -> list[list[int]]:
    from transformers import AutoTokenizer

    from serving.server.app import HFChatTokenizer

    # The server's adapter, not apply_chat_template directly: its return type
    # changed across transformers versions (job 17081361 failed on exactly
    # that with transformers 5.x), and the adapter checks it.
    tok = HFChatTokenizer(AutoTokenizer.from_pretrained(weights))
    return [tok.encode_chat([{"role": "user", "content": p}]) for p in PROMPTS]


def make_backend(cfg, n_kv, n_heads, device, num_blocks, kind):
    kw = dict(num_layers=cfg["num_hidden_layers"], num_blocks=num_blocks, block_size=BLOCK,
              n_kv_heads=n_kv, n_heads=n_heads, head_dim=cfg["head_dim"], device=device)
    if kind == "flashinfer":
        from serving.backends.flashinfer_backend import FlashInferBackend

        return FlashInferBackend(**kw)
    from serving.backends.paged_torch import PagedTorchBackend

    return PagedTorchBackend(**kw)


class _View:
    def __init__(self, seqs):
        self.seqs = seqs


class PagedRunner:
    """Minimal greedy driver over the paged path: prefill all, then decode in lockstep."""

    def __init__(self, model, backend, num_blocks, device):
        self.model, self.backend, self.device = model, backend, device
        self.alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK)
        self.graphs = None

    def enable_graphs(self, sizes=(1, 2, 4, 8, 16, 32, 64), max_pages=128):
        from serving.executor.cuda_graph import DecodeGraphRunner

        scratch = self.alloc.allocate(1)[0]
        self.graphs = DecodeGraphRunner(self.model, self.backend, scratch_block=scratch,
                                        page_size=BLOCK, max_pages_per_seq=max_pages,
                                        sizes=sizes)
        self.graphs.capture()

    def step(self, seqs, new_ids):
        sched = []
        for s, ids in zip(seqs, new_ids, strict=True):
            s.append(len(ids))
            sched.append(ScheduledSeq(blocks=s, new_token_ids=ids))
        if self.graphs is not None:
            view = _View(sched)
            if self.graphs.can_run(view):
                return self.graphs.run(view)
        meta = build_batch_meta(sched, device=self.device, page_size=BLOCK)
        toks = build_token_tensor(sched, device=self.device)
        return self.model.forward_varlen(toks, meta, self.backend)

    def greedy(self, prompts, n_new, *, record_logits=False):
        seqs = [SequenceBlocks(self.alloc, seq_id=i) for i in range(len(prompts))]
        outs = [[] for _ in prompts]
        logits_log = []
        new = [list(p) for p in prompts]
        for _ in range(n_new):
            logits = self.step(seqs, new)
            if record_logits:
                logits_log.append(logits.float().cpu())
            nxt = torch.argmax(logits, dim=-1).tolist()
            for i, t in enumerate(nxt):
                outs[i].append(int(t))
            new = [[int(t)] for t in nxt]
        for s in seqs:
            s.free()
        return outs, logits_log

    def teacher_forced_top1(self, prompt, continuation):
        """Top-1 at every position of prompt+continuation[:-1], in one prefill."""
        s = SequenceBlocks(self.alloc, seq_id=0)
        ids = list(prompt) + list(continuation[:-1])
        # forward_varlen returns only the LAST position's logits, so feed one
        # token at a time after the prompt. Slower, but uses the serving path.
        preds = []
        logits = self.step([s], [list(prompt)])
        preds.append(int(torch.argmax(logits[0])))
        for t in continuation[:-1]:
            logits = self.step([s], [[int(t)]])
            preds.append(int(torch.argmax(logits[0])))
        s.free()
        assert len(preds) == len(continuation), (len(preds), len(continuation), len(ids))
        return preds

    def decode_latency(self, prompt, batch, steps=64, warmup=8):
        seqs = [SequenceBlocks(self.alloc, seq_id=i) for i in range(batch)]
        self.step(seqs, [list(prompt) for _ in range(batch)])
        new = [[1] for _ in range(batch)]
        for _ in range(warmup):
            self.step(seqs, new)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            self.step(seqs, new)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / steps
        for s in seqs:
            s.free()
        return dt


def write(out_dir: Path, name: str, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    p.write_text(json.dumps(payload, indent=2))
    print(f"wrote {p}", flush=True)
    return p


def mode_engine_parity(args, cfg, prompts):
    from engine.model_gpu import LlamaModelGPU

    dev = "cuda:0"
    w = load_llama_weights(args.weights, cfg, device=dev)
    ours, eng = LlamaServing(w, cfg, device=dev), LlamaModelGPU(w, cfg, device=dev)
    res = {}
    for kind in ("paged_torch", "flashinfer"):
        runs = {}
        for name, m in (("ours", ours), ("engine", eng)):
            be = make_backend(cfg, cfg["num_key_value_heads"], cfg["num_attention_heads"],
                              dev, 4096, kind)
            runs[name] = PagedRunner(m, be, 4096, dev).greedy(prompts, args.new_tokens,
                                                              record_logits=True)
            del be
        same_tok = runs["ours"][0] == runs["engine"][0]
        bit = all(torch.equal(a, b) for a, b in zip(runs["ours"][1], runs["engine"][1],
                                                    strict=True))
        res[kind] = {"tokens_identical": same_tok, "logits_bit_identical": bit}
    ok = all(v["tokens_identical"] and v["logits_bit_identical"] for v in res.values())
    return {"mode": "engine-parity", "pass": ok, "backends": res}


def mode_hf_parity(args, cfg, prompts):
    from transformers import AutoModelForCausalLM

    dev = "cuda:0"
    hf = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.float16).to(dev)
    hf.eval()
    conts = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([p], device=dev)
            g = hf.generate(ids, max_new_tokens=args.new_tokens, do_sample=False,
                            attention_mask=torch.ones_like(ids), pad_token_id=0)
            conts.append(g[0, len(p):].tolist())
    del hf
    torch.cuda.empty_cache()

    w = load_llama_weights(args.weights, cfg, device=dev)
    model = LlamaServing(w, cfg, device=dev)
    be = make_backend(cfg, cfg["num_key_value_heads"], cfg["num_attention_heads"],
                      dev, 4096, args.backend)
    run = PagedRunner(model, be, 4096, dev)
    per_prompt, agree, total = [], 0, 0
    for p, c in zip(prompts, conts, strict=True):
        if not c:
            continue
        preds = run.teacher_forced_top1(p, c)
        a = sum(int(x == y) for x, y in zip(preds, c, strict=True))
        per_prompt.append({"len": len(c), "agree": a,
                           "first_disagreement": next((i for i, (x, y) in
                                                       enumerate(zip(preds, c, strict=True))
                                                       if x != y), None)})
        agree += a
        total += len(c)
    rate = agree / max(total, 1)
    return {"mode": "hf-parity", "backend": args.backend, "pass": rate >= args.min_agree,
            "threshold": args.min_agree, "agreement": rate, "positions": total,
            "per_prompt": per_prompt}


def mode_tp(args, cfg, prompts):
    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device(dev))
    pc = ParallelContext(rank=rank, world_size=world)
    t0 = time.perf_counter()
    w = load_llama_weights(args.weights, cfg, device=dev, parallel=pc)
    load_s = time.perf_counter() - t0
    model = LlamaServing(w, cfg, device=dev, parallel=pc)
    be = make_backend(cfg, cfg["num_key_value_heads"] // world,
                      cfg["num_attention_heads"] // world, dev, 4096, args.backend)
    run = PagedRunner(model, be, 4096, dev)
    capture_s = None
    if args.graphs:
        # Every rank captures the same sizes in the same order, so the NCCL
        # all-reduces captured inside each graph pair up across ranks.
        t1 = time.perf_counter()
        run.enable_graphs()
        capture_s = time.perf_counter() - t1
    toks, _ = run.greedy(prompts, args.new_tokens)
    lat = {f"bs{b}_ms": 1e3 * run.decode_latency(prompts[0], b) for b in (1, 16, 64)}
    pc_stats = dict(pc.stats)
    if run.graphs is not None:
        # Release captured graphs (they hold NCCL work) before any teardown:
        # job 17099900 showed teardown hanging while a graph is still alive.
        graph_stats = dict(run.graphs.stats)
        run.graphs = None
        torch.cuda.synchronize()
    else:
        graph_stats = None
    if world > 1:
        dist.barrier()
    if rank != 0:
        if world > 1:
            dist.destroy_process_group()
        return None
    ref_path = Path(args.out) / f"tp1_tokens_{Path(args.weights).name}.json"
    payload = {"mode": "tp", "tp": world, "backend": args.backend, "load_seconds": load_s,
               "cuda_graphs": bool(args.graphs), "graph_capture_seconds": capture_s,
               "graph_stats": graph_stats,
               "decode_step_latency": lat, "collectives_during_run": pc_stats,
               "weight_bytes_per_rank": model.weight_bytes(), "tokens": toks}
    if world == 1 and not args.graphs:
        write(Path(args.out), ref_path.name, {"tokens": toks})
        payload["pass"] = True
    elif ref_path.exists():
        ref = json.loads(ref_path.read_text())["tokens"]
        exact = [a == b for a, b in zip(toks, ref, strict=True)]
        payload["prompts_identical_to_tp1"] = sum(exact)
        payload["prompt_count"] = len(exact)
        # fp16 all-reduce changes summation order; a late flip on a near-tie is
        # expected and reported, not hidden. Gate: >= 6 of 8 exact AND every
        # prompt agrees on its first 16 tokens.
        prefix_ok = all(a[:16] == b[:16] for a, b in zip(toks, ref, strict=True))
        payload["first16_all_agree"] = prefix_ok
        payload["pass"] = sum(exact) >= 6 and prefix_ok
    else:
        payload["pass"] = None
        payload["note"] = f"no tp=1 reference at {ref_path}; run tp=1 first"
    # Write BEFORE teardown: a hang in destroy_process_group must not lose the
    # measurement (job 17082991 lost both tp=2 graph results that way).
    tag = Path(args.weights).name
    write(Path(args.out), f"tp_{tag}_tp{world}{'_graphs' if args.graphs else ''}_"
                          f"{args.backend}.json", payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "tokens"}, indent=1), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mode", choices=["engine-parity", "hf-parity", "tp"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["flashinfer", "paged_torch"], default="flashinfer")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--min-agree", type=float, default=0.98)
    ap.add_argument("--graphs", action="store_true",
                    help="tp mode: CUDA-graph decode on every rank (all-reduces captured)")
    args = ap.parse_args()

    cfg = load_config(args.weights)
    prompts = tokenize(args.weights)
    fn = {"engine-parity": mode_engine_parity, "hf-parity": mode_hf_parity,
          "tp": mode_tp}[args.mode]
    res = fn(args, cfg, prompts)
    if res is None:
        return 0
    res["provenance"] = provenance(args)
    res["model"] = {k: cfg.get(k) for k in ("num_hidden_layers", "hidden_size",
                                             "num_attention_heads", "num_key_value_heads",
                                             "vocab_size")}
    tag = Path(args.weights).name
    suffix = f"_tp{res['tp']}" if args.mode == "tp" else ""
    if args.mode == "tp" and args.graphs:
        suffix += "_graphs"
    write(Path(args.out), f"{args.mode}_{tag}{suffix}_{args.backend}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tokens", "provenance")},
                     indent=1), flush=True)
    return 0 if res.get("pass") in (True, None) else 1


if __name__ == "__main__":
    sys.exit(main())
