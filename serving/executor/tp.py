"""
Tensor-parallel executor: one scheduler, N GPU ranks (Phase 1A).

SHAPE
-----
Rank 0 lives in the server process next to the scheduler. Ranks 1..N-1 are
worker processes, each holding its 1/N weight shard and a KV pool with
n_kv_heads/N heads per block. Every step:

  1. rank 0 turns the SchedulerOutput into a `WirePlan` (plain lists, no
     allocator objects) and broadcasts it over a gloo group;
  2. every rank replays the plan's block ops on ITS pool shard, in order;
  3. every rank builds the same BatchMeta from the same page lists and runs
     the forward pass; the two all-reduces per layer and the logits all-gather
     happen over NCCL inside LlamaServing;
  4. rank 0 samples. Workers discard their (identical) logits.

WHY THE SCHEDULER DOES NOT CHANGE
---------------------------------
Block ids mean the same thing on every rank: each pool has the same number of
blocks, and only the head dimension is split. So one allocator, one radix
trie, one swap ledger — on rank 0 — describe all N pools. This is the payoff of
the Phase 0.2 split: TP is an executor, not a scheduler rewrite. (vLLM V1 has
the same shape: scheduler in the engine-core process, a broadcast to workers.)

WHAT IT COSTS
-------------
The plan broadcast is a pickled object over gloo every step — a host round
trip that a production system replaces with a shared-memory ring (vLLM's
MessageQueue). It is measured, not assumed: `broadcast_ms` in `stats`.

FAILURE MODEL
-------------
A worker that dies leaves rank 0 blocked in a collective until the NCCL
timeout fires. The executor does not try to recover a TP group; it surfaces the
error and the server's fatal-error path (F-007) takes over, which is what the
production engines do too (a TP group is restarted, not healed).
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from serving.memory.block_table import SequenceBlocks
from serving.sampling import sample
from serving.scheduler.output import (
    BlockOp,
    CopyBlock,
    ReleaseSwap,
    SchedulerOutput,
    StepResult,
    SwapIn,
    SwapOut,
)

__all__ = ["TPExecutor", "WirePlan", "FrozenBlocks", "tp_worker_main"]


# ---------------------------------------------------------------------------
# wire format
# ---------------------------------------------------------------------------


class FrozenBlocks(SequenceBlocks):
    """
    A read-only block table rebuilt from plain values on a worker. Reuses
    SequenceBlocks' slot/CSR code unchanged, so every rank computes byte-for-byte
    the metadata rank 0 computes. It owns no blocks and cannot allocate.
    """

    def __init__(self, seq_id: int, block_size: int, block_ids: list[int], num_tokens: int):
        self._alloc = None
        self.seq_id = seq_id
        self.block_size = block_size
        self.block_ids = list(block_ids)
        self.num_tokens = num_tokens
        self._freed = False

    def append(self, n: int):  # pragma: no cover - guard
        raise RuntimeError("FrozenBlocks is read-only")

    def free(self):  # pragma: no cover - guard
        raise RuntimeError("FrozenBlocks owns nothing")


@dataclass
class WireSeq:
    seq_id: int
    block_ids: list[int]
    num_tokens: int
    new_token_ids: list[int]


@dataclass
class WirePlan:
    step: int
    page_size: int
    ops: list[BlockOp] = field(default_factory=list)
    seqs: list[WireSeq] = field(default_factory=list)
    shutdown: bool = False
    # CUDA graphs under TP. Rank 0 decides per step whether the graph path is
    # taken and every rank follows the flag, so all ranks replay the same graph
    # and its captured all-reduces pair up. `capture` carries the
    # DecodeGraphRunner arguments once, at startup.
    graph: bool = False
    capture: dict | None = None

    @classmethod
    def from_output(cls, out: SchedulerOutput) -> WirePlan:
        return cls(
            step=out.step, page_size=out.page_size, ops=list(out.ops),
            seqs=[WireSeq(s.blocks.seq_id, list(s.blocks.block_ids), s.blocks.num_tokens,
                          list(s.new_token_ids)) for s in out.seqs],
        )

    def scheduled(self):
        from serving.engine_iface.batch import ScheduledSeq

        return [ScheduledSeq(blocks=FrozenBlocks(w.seq_id, self.page_size, w.block_ids,
                                                 w.num_tokens),
                             new_token_ids=w.new_token_ids) for w in self.seqs]


@dataclass
class _SeqView:
    """The one attribute DecodeGraphRunner reads from a SchedulerOutput."""

    seqs: list


# ---------------------------------------------------------------------------
# the per-rank engine (identical on every rank)
# ---------------------------------------------------------------------------


class _RankState:
    def __init__(self, model, backend):
        from serving.scheduler.preemption import KVSwapSpace

        self.model, self.backend = model, backend
        self.swap = KVSwapSpace(backend)
        self.graph_runner = None

    def capture(self, cfg: dict) -> None:
        """
        Every rank captures the same sizes in the same order. The NCCL
        all-reduces inside the forward are captured too, so a replay on one
        rank pairs with the same replay on the others, exactly as eager
        steps do. The warm-up forwards (eager, inside capture()) also
        initialize the NCCL communicator before any capture starts.
        """
        from serving.executor.cuda_graph import DecodeGraphRunner

        runner = DecodeGraphRunner(self.model, self.backend, **cfg)
        runner.capture()
        self.graph_runner = runner

    def release(self) -> None:
        """
        Drop captured graphs before the process group goes away. A live graph
        that holds NCCL work makes destroy_process_group hang (diagnosis job
        17099900); releasing it and synchronizing first shuts down in 0.5 s
        (job 17101839).
        """
        if self.graph_runner is not None:
            import torch

            self.graph_runner = None
            torch.cuda.synchronize()

    def run(self, plan: WirePlan, result: StepResult | None):
        from serving.engine_iface.batch import build_batch_meta, build_token_tensor

        if plan.capture is not None:
            self.capture(plan.capture)
            return None
        for op in plan.ops:
            t0 = time.perf_counter()
            if isinstance(op, SwapOut):
                self.swap.stash(op.key, list(op.block_ids))
                if result is not None:
                    result.swap_out_seconds[op.key] = time.perf_counter() - t0
            elif isinstance(op, SwapIn):
                self.swap.restore(op.key, list(op.block_ids), getattr(op, "first_block", None))
                if result is not None:
                    result.swap_in_seconds[op.key] = time.perf_counter() - t0
            elif isinstance(op, ReleaseSwap):
                self.swap.drop(op.key)
            elif isinstance(op, CopyBlock):
                self.backend.copy_block(op.src, op.dst)
            elif type(op).__name__ == "InjectKV":
                # P/D into a TP decode group needs each rank to pull its own
                # head slice from a source with the same TP split. Not built:
                # this project's P/D runs at tp=1 per side.
                raise NotImplementedError("InjectKV under tensor parallelism")
            else:  # pragma: no cover
                raise TypeError(f"unknown block op {op!r}")
        if not plan.seqs:
            return None
        seqs = plan.scheduled()
        if plan.graph:
            return self.graph_runner.run(_SeqView(seqs))
        dev = self.model.device
        meta = build_batch_meta(seqs, device=dev, page_size=plan.page_size)
        tokens = build_token_tensor(seqs, device=dev)
        return self.model.forward_varlen(tokens, meta, self.backend)


class _Heartbeat:
    """
    Per-rank progress marker with a watchdog thread (Phase 1A diagnosis).

    Eager TP serving on H200 wedged with rank 0 inside the gloo plan
    broadcast and rank 1 inside an NCCL all-reduce, one forward ahead
    (jobs 17106105, 17119079). Each rank marks its phase and plan step; if
    a phase outlasts SERVING_STEP_WATCHDOG_S, the rank prints where it is,
    how many all-reduces it has issued, and every thread's stack, once per
    (phase, step). Phase "idle" (rank 0 between steps) never reports.
    """

    def __init__(self, rank: int, parallel=None):
        self.rank, self.parallel = rank, parallel
        self.limit = float(os.environ.get("SERVING_STEP_WATCHDOG_S", "0"))
        self.phase, self.step, self.since = "init", -1, time.monotonic()
        self._reported: tuple | None = None
        # The last plans this rank executed: (step, n_seqs, all_reduce after).
        # Printed on a stall, it shows whether one rank skipped a forward or
        # the other ran a plan twice (job 17125877 could not tell).
        import collections

        self.history: collections.deque = collections.deque(maxlen=8)
        self.dupes = 0
        if self.limit > 0:
            threading.Thread(target=self._watch, name=f"tp-heartbeat-{rank}",
                             daemon=True).start()

    def mark(self, phase: str, step: int) -> None:
        self.phase, self.step, self.since = phase, step, time.monotonic()

    def done(self, step: int, n_seqs: int) -> None:
        n_ar = self.parallel.stats.get("all_reduce") if self.parallel else None
        self.history.append((step, n_seqs, n_ar))
        every = int(os.environ.get("SERVING_TP_MEMLOG_EVERY", "0"))
        if every > 0 and step > 0 and step % every == 0:
            # The eager tp=2 failure (job 17132269) is a cuBLAS launch failing
            # on rank 0 at the same step (~2638) whatever the load: something
            # accumulates per step. Free device memory as the DRIVER sees it
            # catches a leak the caching allocator's counters cannot.
            import torch

            free, total = torch.cuda.mem_get_info()
            print(f"[tp-mem] rank {self.rank} step {step} free_mib={free >> 20} "
                  f"reserved_mib={torch.cuda.memory_reserved() >> 20} "
                  f"allocated_mib={torch.cuda.memory_allocated() >> 20}",
                  file=sys.stderr, flush=True)

    def _watch(self) -> None:
        while True:
            time.sleep(max(1.0, min(5.0, self.limit / 4)))
            phase, step, since = self.phase, self.step, self.since
            held = time.monotonic() - since
            key = (phase, step, since)
            if phase == "idle" or held < self.limit or key == self._reported:
                continue
            self._reported = key
            n_ar = self.parallel.stats.get("all_reduce") if self.parallel else None
            n_ag = self.parallel.stats.get("all_gather") if self.parallel else None
            print(f"[tp-watchdog] rank {self.rank} held phase={phase} step={step} "
                  f"for {held:.0f}s; all_reduce={n_ar} all_gather={n_ag}; "
                  f"last plans (step, n_seqs, all_reduce after)={list(self.history)}",
                  file=sys.stderr, flush=True)
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)


def _build_rank(weights_path: str, rank: int, world: int, device: str, backend_kind: str,
                num_blocks: int, block_size: int, reduce_in_fp32: bool, group=None):
    from serving.model.llama import LlamaServing
    from serving.model.loader import load_config, load_llama_weights
    from serving.parallel.context import ParallelContext

    pc = ParallelContext(rank=rank, world_size=world, group=group,
                         reduce_in_fp32=reduce_in_fp32)
    cfg = load_config(weights_path)
    model = LlamaServing(load_llama_weights(weights_path, cfg, device=device, parallel=pc),
                         cfg, device=device, parallel=pc)
    kw = dict(num_layers=cfg["num_hidden_layers"], num_blocks=num_blocks,
              block_size=block_size, n_kv_heads=cfg["num_key_value_heads"] // world,
              n_heads=cfg["num_attention_heads"] // world, head_dim=cfg["head_dim"],
              device=device)
    if backend_kind == "flashinfer":
        from serving.backends.flashinfer_backend import FlashInferBackend

        backend = FlashInferBackend(**kw)
    else:
        from serving.backends.paged_torch import PagedTorchBackend

        backend = PagedTorchBackend(**kw)
    return model, backend, pc, cfg


def _init_groups(rank: int, world: int, port: int, device: str):
    """Default group = NCCL on GPU (gloo on CPU) for collectives; a gloo group for the plan."""
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    # Every rank is on this node, so the gloo plan channel belongs on loopback.
    # Left alone, gloo binds the interface behind the hostname (172.27.x on
    # cluster H200 nodes), and rank 0 wedged inside the per-step plan broadcast
    # there while rank 1 waited in an all-reduce (jobs 17106105, 17081615,
    # stack from 17119079).
    if os.environ["MASTER_ADDR"] in ("127.0.0.1", "localhost"):
        import socket

        names = {name for _, name in socket.if_nameindex()}
        loopback = next((n for n in ("lo", "lo0") if n in names), None)   # Linux, macOS
        if loopback is not None:
            os.environ.setdefault("GLOO_SOCKET_IFNAME", loopback)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
        dist.init_process_group("nccl", rank=rank, world_size=world,
                                device_id=torch.device(device))
        ctrl = dist.new_group(backend="gloo")
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world)
        ctrl = dist.new_group(backend="gloo")
    return ctrl


def tp_worker_main(rank: int, world: int, port: int, weights_path: str, devices: list[str],
                   backend_kind: str, num_blocks: int, block_size: int,
                   reduce_in_fp32: bool) -> None:
    """Entry point for ranks 1..N-1. `rank` arrives 0-based from mp.spawn; shift by one."""
    import torch.distributed as dist

    rank = rank + 1
    device = devices[rank]
    ctrl = _init_groups(rank, world, port, device)
    model, backend, pc, _ = _build_rank(weights_path, rank, world, device, backend_kind,
                                        num_blocks, block_size, reduce_in_fp32)
    state = _RankState(model, backend)
    beat = _Heartbeat(rank, pc)
    dist.barrier(group=ctrl)                      # ready
    box: list[Any] = [None]
    last = -1
    try:
        while True:
            beat.mark("recv", last)
            dist.broadcast_object_list(box, src=0, group=ctrl)
            plan: WirePlan = box[0]
            if plan.shutdown:
                break
            if 0 <= plan.step <= last:
                # Step numbers only increase. Running a plan twice issues
                # collectives rank 0 never matches, which deadlocks the group.
                print(f"[tp] rank {rank} got plan step {plan.step} again (last ran "
                      f"{last}); NOT re-running it", file=sys.stderr, flush=True)
                beat.dupes += 1
                continue
            last = plan.step
            beat.mark("run", plan.step)
            state.run(plan, None)
            beat.done(plan.step, len(plan.seqs))
        state.release()
        dist.barrier(group=ctrl)                  # every rank released its graphs
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# rank 0: the executor the scheduler talks to
# ---------------------------------------------------------------------------


class TPExecutor:
    """
    Executor protocol over a TP group. Construct it in the server process; it
    spawns ranks 1..N-1 and becomes rank 0 itself.
    """

    def __init__(self, weights_path: str, tp: int, *, devices: list[str] | None = None,
                 backend_kind: str = "flashinfer", num_blocks: int, block_size: int = 16,
                 reduce_in_fp32: bool = False, port: int | None = None):
        import socket

        import torch.distributed as dist
        import torch.multiprocessing as mp

        if devices is None:
            devices = [f"cuda:{i}" for i in range(tp)]
        if len(devices) != tp:
            raise ValueError(f"tp={tp} but {len(devices)} devices given")
        if port is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.tp = tp
        self.stats = {"broadcast_ms_total": 0.0, "steps": 0}
        self._workers = mp.start_processes(
            tp_worker_main, nprocs=tp - 1, join=False, start_method="spawn",
            args=(tp, port, weights_path, devices, backend_kind, num_blocks, block_size,
                  reduce_in_fp32),
        ) if tp > 1 else None
        self._ctrl = _init_groups(0, tp, port, devices[0]) if tp > 1 else None
        self.model, self.backend, self.parallel, self.config = _build_rank(
            weights_path, 0, tp, devices[0], backend_kind, num_blocks, block_size,
            reduce_in_fp32)
        self._state = _RankState(self.model, self.backend)
        self._beat = _Heartbeat(0, self.parallel)
        self.generator: torch.Generator | None = None
        if tp > 1:
            dist.barrier(group=self._ctrl)

    @property
    def device(self) -> torch.device:
        return self.model.device

    def swap_block_bytes(self) -> int:
        # Host memory is spent on EVERY rank: the budget must count all of it.
        return self._state.swap.bytes_for(1) * self.tp

    def _broadcast(self, plan: WirePlan) -> None:
        import torch.distributed as dist

        t0 = time.perf_counter()
        dist.broadcast_object_list([plan], src=0, group=self._ctrl)
        self.stats["broadcast_ms_total"] += 1e3 * (time.perf_counter() - t0)

    @property
    def graph_runner(self):
        return self._state.graph_runner

    def enable_cuda_graphs(self, *, scratch_block: int, page_size: int,
                           max_pages_per_seq: int, sizes) -> None:
        """Capture decode graphs on every rank (rank 0 last, after the broadcast)."""
        cfg = {"scratch_block": int(scratch_block), "page_size": int(page_size),
               "max_pages_per_seq": int(max_pages_per_seq), "sizes": tuple(sizes)}
        if self.tp > 1:
            self._broadcast(WirePlan(step=-2, page_size=page_size, capture=cfg))
        self._state.capture(cfg)

    def execute(self, out: SchedulerOutput) -> StepResult:
        plan = WirePlan.from_output(out)
        runner = self._state.graph_runner
        if runner is not None:
            if out.seqs and runner.can_run(out):
                plan.graph = True
            elif out.seqs:
                runner.stats["eager_fallbacks"] += 1
        beat = self._beat
        if self.tp > 1:
            beat.mark("broadcast", plan.step)
            self._broadcast(plan)
        beat.mark("run", plan.step)
        result = StepResult()
        logits = self._state.run(plan, result)
        self.stats["steps"] += 1
        if logits is not None:
            beat.mark("sample", plan.step)
            result.next_token_ids = sample(logits, out.sampling or None,
                                           out.token_index or None, self.generator)
        beat.done(plan.step, len(plan.seqs))
        beat.mark("idle", plan.step)
        return result

    def shutdown(self) -> None:
        if self.tp > 1 and self._workers is not None:
            import torch.distributed as dist

            self._broadcast(WirePlan(step=-1, page_size=0, shutdown=True))
            self._state.release()
            dist.barrier(group=self._ctrl)        # pairs with the workers' barrier
            self._workers.join()
            dist.destroy_process_group()
            self._workers = None
