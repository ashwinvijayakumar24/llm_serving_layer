"""
Minimal reproduction for the tp=2 CUDA-graph hang (job 17082991).

Captures a lone dist.all_reduce inside torch.cuda.graph and replays it, under
each capture_error_mode, with a short process-group timeout so a hang fails
in seconds instead of after the 480 s watchdog. Prints one line per variant.

    torchrun --standalone --nproc-per-node 2 scripts/diag_nccl_graph.py MODE
    MODE: global | thread_local | relaxed
"""

import datetime
import os
import sys
import time

import torch
import torch.distributed as dist


def main():
    mode = sys.argv[1]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"),
                            timeout=datetime.timedelta(seconds=60))
    x = torch.full((4096,), float(rank + 1), device="cuda")
    dist.all_reduce(x)                         # eager: initializes the communicator
    torch.cuda.synchronize()
    stage = "warmup"
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                y = x.clone()
                dist.all_reduce(y)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        stage = "capture"
        g = torch.cuda.CUDAGraph()
        static = torch.full((4096,), float(rank + 1), device="cuda")
        with torch.cuda.graph(g, capture_error_mode=mode):
            dist.all_reduce(static)
        torch.cuda.synchronize()
        stage = "replay"
        expect = sum(range(1, world + 1))
        t0 = time.perf_counter()
        static.fill_(float(rank + 1))
        g.replay()                              # first replay: includes graph upload
        torch.cuda.synchronize()
        first_us = (time.perf_counter() - t0) * 1e6
        ok = torch.allclose(static, torch.full_like(static, float(expect)))
        n = 200
        t0 = time.perf_counter()
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
        warm_us = (time.perf_counter() - t0) * 1e6 / n
        t0 = time.perf_counter()
        for _ in range(n):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        eager_us = (time.perf_counter() - t0) * 1e6 / n
        print(f"rank {rank} mode {mode}: OK correct={ok} first_replay={first_us:.0f}us "
              f"warm_replay={warm_us:.1f}us eager_all_reduce={eager_us:.1f}us", flush=True)
        stage = "teardown"
        # Release the graph (and the NCCL work it captured) BEFORE tearing the
        # process group down; job 17099900 hung in teardown with the graph alive.
        del g
        torch.cuda.synchronize()
        dist.barrier()
        print(f"rank {rank} mode {mode}: barrier after graph release OK", flush=True)
    except Exception as exc:                   # noqa: BLE001
        print(f"rank {rank} mode {mode}: FAILED at {stage}: {type(exc).__name__}: {exc}",
              flush=True)
    t0 = time.perf_counter()
    dist.destroy_process_group()
    print(f"rank {rank} mode {mode}: destroy_process_group OK "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
