"""
Phase 0.4: where does a decode step's time go?

Runs the REAL scheduler + UniprocExecutor + attention backend on real weights,
holds a steady decode batch at a fixed context length, and splits each step
into the parts the CUDA-graph decision depends on:

  sched_ms    Scheduler.step() minus executor.execute(): pure-Python bookkeeping
  meta_ms     build_batch_meta + token tensor (host work + small H2D copies)
  fwd_cpu_ms  wall time for forward_varlen to RETURN (kernel launches, plus any
              host sync inside the backend, e.g. FlashInfer planning)
  gpu_ms      CUDA-event time for the forward pass on the device
  sample_ms   sampling + the one .tolist() sync
  step_ms     wall time of the whole Scheduler.step()

host_fraction = 1 - gpu_ms / step_ms is the share of the step the GPU spends
waiting on the host. The plan's rule: build CUDA-graph decode (0.5) only if
host_fraction > 0.25 at the batch sizes that matter.

    python scripts/profile_step.py --weights W --out results/p04_profile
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

from scripts.gate_model import make_backend, provenance  # noqa: E402
from serving.engine_iface.batch import build_batch_meta, build_token_tensor  # noqa: E402
from serving.executor.uniproc import UniprocExecutor  # noqa: E402
from serving.memory.allocator import BlockAllocator  # noqa: E402
from serving.model.llama import LlamaServing  # noqa: E402
from serving.model.loader import load_config, load_llama_weights  # noqa: E402
from serving.sampling import sample  # noqa: E402
from serving.scheduler.scheduler import Request, Scheduler, SchedulerConfig  # noqa: E402

BLOCK = 16


class TimedExecutor(UniprocExecutor):
    def __init__(self, model, backend):
        super().__init__(model, backend)
        self.rec: dict | None = None

    def execute(self, out):
        if not out.has_forward or out.ops:
            return super().execute(out)
        from serving.scheduler.output import StepResult

        r = {}
        t0 = time.perf_counter()
        meta = build_batch_meta(out.seqs, device=self.device, page_size=out.page_size)
        tokens = build_token_tensor(out.seqs, device=self.device)
        t1 = time.perf_counter()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        logits = self.model.forward_varlen(tokens, meta, self.backend)
        ev1.record()
        t2 = time.perf_counter()
        ids = sample(logits, out.sampling or None, out.token_index or None, self.generator)
        t3 = time.perf_counter()
        r["meta_ms"] = 1e3 * (t1 - t0)
        r["fwd_cpu_ms"] = 1e3 * (t2 - t1)
        r["sample_ms"] = 1e3 * (t3 - t2)
        r["exec_ms"] = 1e3 * (t3 - t0)
        r["_ev"] = (ev0, ev1)
        self.rec = r
        return StepResult(next_token_ids=ids)


def profile_point(model, cfg, kind, batch, ctx, steps, dev):
    need = batch * ((ctx + steps + 64) // BLOCK + 2)
    be = make_backend(cfg, cfg["num_key_value_heads"], cfg["num_attention_heads"], dev, need, kind)
    alloc = BlockAllocator(num_blocks=need, block_size=BLOCK)
    sched = Scheduler(model, be, alloc,
                      SchedulerConfig(max_batch_size=batch, max_prefill_tokens=max(ctx, 512)),
                      executor=TimedExecutor(model, be))
    g = torch.Generator().manual_seed(batch * 7919 + ctx)
    for i in range(batch):
        ids = torch.randint(200, 30000, (ctx,), generator=g).tolist()
        sched.add_request(Request(request_id=f"r{i}", prompt_ids=ids,
                                  max_tokens=steps + 32, ignore_eos=True))
    # Prefill everything, then warm up decode.
    while any(not r.prefill_done for r in sched.running) or sched.waiting:
        sched.step()
    for _ in range(8):
        sched.step()
    torch.cuda.synchronize()

    rows = []
    for _ in range(steps):
        t0 = time.perf_counter()
        st = sched.step()
        t1 = time.perf_counter()
        rec = sched.executor.rec
        sched.executor.rec = None
        if rec is None or st.n_decode != batch:
            continue
        ev0, ev1 = rec.pop("_ev")
        ev1.synchronize()
        rec["gpu_ms"] = ev0.elapsed_time(ev1)
        rec["step_ms"] = 1e3 * (t1 - t0)
        rec["sched_ms"] = rec["step_ms"] - rec["exec_ms"]
        rows.append(rec)
    # TRUE device time. CUDA events bracketing the forward include every gap
    # in which the GPU sat idle waiting for Python to launch the next kernel,
    # so when the step is launch-bound gpu_ms ~= fwd_cpu_ms and hides exactly
    # the overhead this profile exists to find (seen in job 17081509, 1B on
    # L40S). Summing kernel durations from the profiler does not have that gap.
    from torch.profiler import ProfilerActivity, profile

    prof_steps = 4
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(prof_steps):
            sched.step()
        torch.cuda.synchronize()
    kernel_us = sum(e.self_device_time_total for e in prof.key_averages())
    kernel_ms = kernel_us / 1e3 / prof_steps
    del sched, be
    torch.cuda.empty_cache()

    def med(k):
        return statistics.median(r[k] for r in rows)

    keys = ["step_ms", "sched_ms", "meta_ms", "fwd_cpu_ms", "gpu_ms", "sample_ms"]
    res = {k: med(k) for k in keys}
    res["p90_step_ms"] = sorted(r["step_ms"] for r in rows)[int(0.9 * (len(rows) - 1))]
    res["kernel_ms"] = kernel_ms
    # GPU idle share of the step: what CUDA graphs (or any launch-overhead fix)
    # could at best recover. The decision input for 0.5.
    res["host_fraction"] = max(0.0, 1 - kernel_ms / res["step_ms"])
    res["event_host_fraction"] = max(0.0, 1 - res["gpu_ms"] / res["step_ms"])
    res["launch_bound"] = res["fwd_cpu_ms"] >= 0.9 * res["gpu_ms"]
    res["decode_tok_per_s"] = batch / (res["step_ms"] / 1e3)
    res.update(batch=batch, ctx=ctx, backend=kind, samples=len(rows))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", default="flashinfer,paged_torch")
    ap.add_argument("--batches", default="1,8,32,64")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args()

    dev = "cuda:0"
    cfg = load_config(args.weights)
    model = LlamaServing(load_llama_weights(args.weights, cfg, device=dev), cfg, device=dev)
    points = []
    for kind in args.backends.split(","):
        for b in (int(x) for x in args.batches.split(",")):
            try:
                p = profile_point(model, cfg, kind, b, args.ctx, args.steps, dev)
            except torch.cuda.OutOfMemoryError as e:
                p = {"batch": b, "ctx": args.ctx, "backend": kind, "error": f"OOM: {e}"}
                torch.cuda.empty_cache()
            points.append(p)
            print(json.dumps(p), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"profile_{Path(args.weights).name}_{torch.cuda.get_device_name(0).replace(' ', '_')}"
    payload = {"points": points, "provenance": provenance(args),
               "decision_rule": "build CUDA-graph decode iff host_fraction > 0.25 "
                                "at batch sizes that matter"}
    (out / f"{name}.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {out / name}.json")


if __name__ == "__main__":
    main()
