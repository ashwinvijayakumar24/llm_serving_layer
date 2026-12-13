"""
Phase 0.5 gate and benchmark: CUDA-graph decode vs eager, same scheduler.

  correctness  24 requests with staggered prompt lengths, greedy, 64 tokens,
               run eager and with graphs. Reports how many requests are
               token-identical and where any divergence starts. Bit-identity is
               NOT assumed (padded shapes may change cuBLAS kernel choice).
  speed        steady decode at context 1024, batch 1/8/32/64: median step
               time eager vs graphs, through the real scheduler and executor.

    python scripts/gate_cuda_graph.py --weights W --out results/p05_cuda_graph
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor" / "llm_inference_engine")]

from scripts.gate_model import provenance  # noqa: E402
from serving.backends.flashinfer_backend import FlashInferBackend  # noqa: E402
from serving.executor.cuda_graph import DecodeGraphRunner  # noqa: E402
from serving.memory.allocator import BlockAllocator  # noqa: E402
from serving.model.llama import LlamaServing  # noqa: E402
from serving.model.loader import load_config, load_llama_weights  # noqa: E402
from serving.scheduler.scheduler import Request, Scheduler, SchedulerConfig  # noqa: E402

BLOCK = 16
NUM_BLOCKS = 8192
MAX_PAGES = 160          # 2560 tokens per sequence


def stack(model, cfg, graphs: bool, max_batch: int):
    be = FlashInferBackend(num_layers=cfg["num_hidden_layers"], num_blocks=NUM_BLOCKS,
                           block_size=BLOCK, n_kv_heads=cfg["num_key_value_heads"],
                           n_heads=cfg["num_attention_heads"], head_dim=cfg["head_dim"],
                           device=str(model.device))
    alloc = BlockAllocator(num_blocks=NUM_BLOCKS, block_size=BLOCK)
    sched = Scheduler(model, be, alloc, SchedulerConfig(max_batch_size=max_batch,
                                                        max_prefill_tokens=2048))
    capture_s = 0.0
    if graphs:
        scratch = alloc.allocate(1)[0]
        runner = DecodeGraphRunner(model, be, scratch_block=scratch, page_size=BLOCK,
                                   max_pages_per_seq=MAX_PAGES)
        t0 = time.perf_counter()
        runner.capture()
        capture_s = time.perf_counter() - t0
        sched.executor.graph_runner = runner
    return sched, capture_s


def correctness(model, cfg):
    g = torch.Generator().manual_seed(5)
    reqs = [(f"r{i}", torch.randint(200, 30000, (17 + 37 * i,), generator=g).tolist())
            for i in range(24)]
    outs = {}
    stats = None
    for graphs in (False, True):
        sched, _ = stack(model, cfg, graphs, 32)
        for rid, ids in reqs:
            sched.add_request(Request(request_id=rid, prompt_ids=ids, max_tokens=64,
                                      ignore_eos=True))
        sched.run_until_idle()
        outs[graphs] = {r.request_id: r.output_ids for r in sched.finished}
        if graphs:
            stats = dict(sched.executor.graph_runner.stats)
        del sched
        torch.cuda.empty_cache()
    per = {}
    for rid, _ in reqs:
        a, b = outs[False][rid], outs[True][rid]
        per[rid] = next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
    identical = sum(1 for v in per.values() if v is None)
    return {"requests": len(reqs), "identical": identical,
            "first_divergence": {k: v for k, v in per.items() if v is not None},
            "graph_stats": stats}


def speed(model, cfg, batches, ctx=1024, steps=64):
    rows = []
    for b in batches:
        row = {"batch": b, "ctx": ctx}
        for graphs in (False, True):
            sched, cap = stack(model, cfg, graphs, b)
            g = torch.Generator().manual_seed(b)
            for i in range(b):
                sched.add_request(Request(request_id=f"s{i}",
                                          prompt_ids=torch.randint(200, 30000, (ctx,),
                                                                   generator=g).tolist(),
                                          max_tokens=steps + 32, ignore_eos=True))
            while sched.waiting or any(not r.prefill_done for r in sched.running):
                sched.step()
            for _ in range(8):
                sched.step()
            torch.cuda.synchronize()
            times = []
            for _ in range(steps):
                t0 = time.perf_counter()
                st = sched.step()
                times.append(1e3 * (time.perf_counter() - t0))
                if st.n_decode != b:
                    times.pop()
            key = "graph" if graphs else "eager"
            row[f"{key}_step_ms"] = statistics.median(times)
            row[f"{key}_tok_per_s"] = b / (row[f"{key}_step_ms"] / 1e3)
            if graphs:
                row["capture_s"] = cap
                row["graph_stats"] = dict(sched.executor.graph_runner.stats)
            del sched
            torch.cuda.empty_cache()
        row["speedup"] = row["eager_step_ms"] / row["graph_step_ms"]
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", default="1,8,32,64")
    args = ap.parse_args()
    cfg = load_config(args.weights)
    model = LlamaServing(load_llama_weights(args.weights, cfg, device="cuda:0"), cfg,
                         device="cuda:0")
    res = {"correctness": correctness(model, cfg)}
    print(json.dumps(res["correctness"]), flush=True)
    res["speed"] = speed(model, cfg, [int(x) for x in args.batches.split(",")])
    res["provenance"] = provenance(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = (f"cuda_graph_{Path(args.weights).name}_"
            f"{torch.cuda.get_device_name(0).replace(' ', '_')}.json")
    (out / name).write_text(json.dumps(res, indent=2))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
