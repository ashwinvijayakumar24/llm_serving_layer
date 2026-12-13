"""
Phase 3: session KV retention across tool waits.

The correctness bar is the same one every KV-moving feature in this project
has met: OUTPUT IS TOKEN-IDENTICAL to a run with no cache at all. Each policy
reaches the next turn's KV a different way (still cached, pinned, or copied
back from host, possibly only its evicted tail), and any mistake in that path
shows up as a token difference, not as an error.
"""

from __future__ import annotations

import pytest
import torch

from serving.backends.paged_torch import PagedTorchBackend
from serving.cache.radix import RadixCache
from serving.memory.allocator import BlockAllocator
from serving.scheduler.output import SwapIn
from serving.scheduler.retention import Retention, RetentionConfig
from serving.scheduler.scheduler import Request, Scheduler, SchedulerConfig
from tests.test_preemption import (
    BLOCK,
    DTYPE,
    HEAD_DIM,
    N_HEADS,
    N_KV_HEADS,
    N_LAYERS,
    TinyPagedModel,
)

POOL = 40          # blocks of 4 tokens: tight enough that filler work evicts idle sessions
TURNS = 3
OUT = 6


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(scope="module")
def model():
    return TinyPagedModel()


class RecordingStack:
    def __init__(self, model, policy: Retention | None, pool=POOL, cache=True, **rk):
        self.alloc = BlockAllocator(num_blocks=pool, block_size=BLOCK)
        self.backend = PagedTorchBackend(
            num_layers=N_LAYERS, num_blocks=pool, block_size=BLOCK, n_kv_heads=N_KV_HEADS,
            n_heads=N_HEADS, head_dim=HEAD_DIM, device="cpu", dtype=DTYPE)
        rc = RadixCache(self.alloc, block_copy=self.backend.copy_block) if cache else None
        rcfg = RetentionConfig(policy=policy, **rk) if policy is not None else None
        self.sched = Scheduler(model, self.backend, self.alloc,
                               SchedulerConfig(max_batch_size=4), prefix_cache=rc,
                               retention=rcfg)
        self.clock = Clock()
        self.sched.clock = self.clock
        self.swap_ins: list[SwapIn] = []
        ex = self.sched.executor
        orig = ex.execute

        def execute(out):
            self.swap_ins += [op for op in out.ops if isinstance(op, SwapIn)]
            return orig(out)

        ex.execute = execute


def tool_result(session: int, turn: int) -> list[int]:
    return [(7 * session + 3 * turn + i) % 50 + 10 for i in range(5 + 2 * turn)]


def drive(st: RecordingStack, wait_s: float, filler: bool = True) -> dict[str, list[int]]:
    """Two sessions, TURNS turns each; between turns a tool wait and unrelated work."""
    s = st.sched
    history = {0: [1, 2, 3, 4, 5, 6, 7, 8, 9], 1: [11, 12, 13, 14, 15, 16, 17]}
    outputs: dict[str, list[int]] = {}
    for turn in range(TURNS):
        for sid in (0, 1):
            s.add_request(Request(
                request_id=f"s{sid}t{turn}", prompt_ids=list(history[sid]), max_tokens=OUT,
                ignore_eos=True, session_id=f"sess{sid}",
                session_returns=turn < TURNS - 1, tool="search"))
        s.run_until_idle(4000)
        for sid in (0, 1):
            req = next(r for r in s.finished if r.request_id == f"s{sid}t{turn}")
            outputs[req.request_id] = list(req.output_ids)
            history[sid] = history[sid] + list(req.output_ids) + tool_result(sid, turn)
        if turn < TURNS - 1:
            st.clock.t += wait_s
            if filler:
                # Unrelated traffic during the tool wait: enough to need most of
                # the pool, so an idle evictable session does not survive it.
                for k in range(4):
                    s.add_request(Request(request_id=f"f{turn}{k}",
                                          prompt_ids=[40 + k + turn, 41, 42, 43, 44, 45] * 6,
                                          max_tokens=8, ignore_eos=True))
                s.run_until_idle(4000)
    return outputs


@pytest.fixture(scope="module")
def reference(model):
    st = RecordingStack(model, None, pool=400, cache=False)
    return drive(st, wait_s=1.0)


def stats(st: RecordingStack) -> dict:
    return st.sched.retention.snapshot()


def test_drop_is_identical_and_recomputes_under_pressure(model, reference):
    st = RecordingStack(model, Retention.DROP)
    assert drive(st, 1.0) == reference
    r = stats(st)
    assert r["resumes"] == 2 * (TURNS - 1)
    assert r["resume_recomputed_tokens"] > 0, "the filler did not evict anything; rig is too roomy"


def test_pin_survives_filler_and_needs_no_recompute(model, reference):
    st = RecordingStack(model, Retention.PIN, pin_ttl_s=30, max_pinned_fraction=0.9)
    assert drive(st, 1.0) == reference
    r = stats(st)
    assert r["pins_consumed"] == 2 * (TURNS - 1)
    assert r["resume_full_hits"] == r["resumes"] == 2 * (TURNS - 1)
    assert r["pinned_block_seconds"] > 0 and r["pinned_blocks"] == 0
    st.alloc.check_invariants()


def test_pin_that_expires_degrades_to_drop(model, reference):
    st = RecordingStack(model, Retention.PIN, pin_ttl_s=0.5, max_pinned_fraction=0.9)
    assert drive(st, 1.0) == reference
    r = stats(st)
    assert r["pins_expired"] == 2 * (TURNS - 1) and r["pins_consumed"] == 0


def test_pin_cap_degrades_to_drop(model, reference):
    st = RecordingStack(model, Retention.PIN, pin_ttl_s=30, max_pinned_fraction=0.01)
    assert drive(st, 1.0) == reference
    assert stats(st)["pins_capped"] == 2 * (TURNS - 1)


def test_offload_restores_evicted_tail_and_is_identical(model, reference):
    st = RecordingStack(model, Retention.OFFLOAD)
    assert drive(st, 1.0) == reference
    r = stats(st)
    assert r["offload_blocks_out"] > 0 and r["offload_blocks_in"] > 0
    assert r["resume_full_hits"] == r["resumes"], "a restored session still recomputed"
    assert st.swap_ins, "no restore was issued"
    assert st.sched._swap.num_swapped == 0, "host copies leaked"
    st.alloc.check_invariants()


def test_offload_partial_restore_path_is_exercised(model, reference):
    # A bigger pool keeps the head of each history cached while the tail is
    # evicted, so the restore starts mid-sequence (first_block > 0).
    st = RecordingStack(model, Retention.OFFLOAD, pool=48)
    assert drive(st, 1.0) == reference
    if not any((op.first_block or 0) > 0 for op in st.swap_ins):
        pytest.skip("pool size did not produce a partial eviction on this model")


def test_no_filler_means_nothing_to_restore(model, reference):
    st = RecordingStack(model, Retention.OFFLOAD, pool=400)
    assert drive(st, 1.0, filler=False) == reference
    r = stats(st)
    assert r["offload_blocks_in"] == 0 and r["offload_restore_not_needed"] == 2 * (TURNS - 1)


def test_adaptive_is_identical_and_chooses_by_cost(model, reference):
    st = RecordingStack(model, Retention.ADAPTIVE)
    assert drive(st, 1.0) == reference
    mgr = st.sched.retention
    pool = 800_000          # an 8B model's KV pool on an H200, in tokens
    # No pressure: dropping costs nothing.
    c0 = mgr.costs(tokens=4000, wait_s=2.0, pressure=0.0, pool_tokens=pool)
    assert min(c0, key=c0.get) is Retention.DROP
    # High pressure, short wait: holding the memory is cheapest.
    c1 = mgr.costs(tokens=4000, wait_s=1.0, pressure=0.9, pool_tokens=pool)
    assert min(c1, key=c1.get) is Retention.PIN
    # High pressure, long wait: copy out and back beats recompute and holding.
    c2 = mgr.costs(tokens=4000, wait_s=30.0, pressure=0.9, pool_tokens=pool)
    assert min(c2, key=c2.get) is Retention.OFFLOAD
    # The crossover between PIN and OFFLOAD is the wait at which holding
    # L tokens costs as much as copying them both ways (~9 s here).
    cross = 0.005 * pool * 1.9 / (1000 * 0.9)
    lo = mgr.costs(4000, cross * 0.9, 0.9, pool)
    hi = mgr.costs(4000, cross * 1.1, 0.9, pool)
    assert lo[Retention.PIN] < lo[Retention.OFFLOAD] and hi[Retention.PIN] > hi[Retention.OFFLOAD]


def test_wait_predictor_learns_per_tool(model):
    st = RecordingStack(model, Retention.ADAPTIVE)
    p = st.sched.retention.predictor
    assert p.predict("search", None) == 2.0
    for w in (0.1, 0.2, 0.3):
        p.observe("search", w)
    assert p.predict("search", None) == pytest.approx(0.2)
    assert p.predict("search", 9.0) == 9.0
    assert p.predict("compile", None) == 2.0


def test_non_session_requests_are_untouched(model):
    st = RecordingStack(model, Retention.PIN, pin_ttl_s=30)
    st.sched.add_request(Request(request_id="x", prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                                 max_tokens=4, ignore_eos=True))
    st.sched.run_until_idle(100)
    assert stats(st)["retired_sessions"] == 0 and st.sched.retention.pinned_blocks == 0


# -- session-aware queue order --------------------------------------------------


def _order_stack(model, order):
    alloc = BlockAllocator(num_blocks=200, block_size=BLOCK)
    backend = PagedTorchBackend(num_layers=N_LAYERS, num_blocks=200, block_size=BLOCK,
                                n_kv_heads=N_KV_HEADS, n_heads=N_HEADS, head_dim=HEAD_DIM,
                                device="cpu", dtype=DTYPE)
    return Scheduler(model, backend, alloc,
                     SchedulerConfig(max_batch_size=1, queue_order=order))


def _admission_order(model, order):
    s = _order_stack(model, order)
    # Session "old" ran a first turn earlier and has been served; it comes back
    # after two NEW sessions have queued.
    s.add_request(Request(request_id="old-t0", prompt_ids=[1, 2, 3, 4, 5, 6] * 3,
                          max_tokens=4, ignore_eos=True, session_id="old",
                          session_returns=True))
    s.run_until_idle(500)
    for rid, sid in (("new1", "n1"), ("new2", "n2"), ("old-t1", "old")):
        s.add_request(Request(request_id=rid, prompt_ids=[7, 8, 9, 10] * (2 if sid == "old" else 1),
                              max_tokens=4, ignore_eos=True, session_id=sid,
                              session_returns=sid == "old"))
    s.run_until_idle(500)
    return [r.request_id for r in s.finished][1:]


def test_fcfs_puts_a_returning_session_at_the_back(model):
    assert _admission_order(model, "fcfs") == ["new1", "new2", "old-t1"]


def test_session_fcfs_serves_the_older_session_first(model):
    assert _admission_order(model, "session_fcfs") == ["old-t1", "new1", "new2"]


def test_session_las_serves_the_least_served_sessions_first(model):
    assert _admission_order(model, "session_las") == ["new1", "new2", "old-t1"]


def test_session_las_reorders_by_service_received(model):
    s = _order_stack(model, "session_las")
    s.add_request(Request(request_id="big-t0", prompt_ids=[1, 2, 3, 4] * 8, max_tokens=12,
                          ignore_eos=True, session_id="big", session_returns=True))
    s.add_request(Request(request_id="small-t0", prompt_ids=[5, 6, 7, 8], max_tokens=2,
                          ignore_eos=True, session_id="small", session_returns=True))
    s.run_until_idle(500)
    # big returns FIRST, but has been served far more tokens than small.
    for rid, sid in (("big-t1", "big"), ("small-t1", "small")):
        s.add_request(Request(request_id=rid, prompt_ids=[9, 10, 11, 12], max_tokens=2,
                              ignore_eos=True, session_id=sid))
    s.run_until_idle(500)
    assert [r.request_id for r in s.finished][2:] == ["small-t1", "big-t1"]
    assert s._session_service == {} and s._session_first == {}, "finished sessions leaked"


# -- pinned host slab ------------------------------------------------------------


def _slab_space(model, slab_blocks):
    from serving.scheduler.preemption import KVSwapSpace

    backend = PagedTorchBackend(num_layers=N_LAYERS, num_blocks=64, block_size=BLOCK,
                                n_kv_heads=N_KV_HEADS, n_heads=N_HEADS, head_dim=HEAD_DIM,
                                device="cpu", dtype=DTYPE)
    for layer in range(N_LAYERS):
        backend.k_pool[layer].copy_(torch.randn_like(backend.k_pool[layer]))
        backend.v_pool[layer].copy_(torch.randn_like(backend.v_pool[layer]))
    return backend, KVSwapSpace(backend, slab_blocks=slab_blocks)


def test_slab_round_trip_through_fragmented_rows(model):
    backend, sp = _slab_space(model, slab_blocks=10)
    sp.stash(1, [0, 1, 2])
    sp.stash(2, [3, 4])
    sp.stash(3, [5, 6, 7])
    sp.drop(2)                                   # hole at rows 3-4
    sp.stash(4, [8, 9, 10, 11])                  # needs 4: rows 3,4 + 8,9 (two runs)
    assert sp.slab_free_blocks == 0
    src = [8, 9, 10, 11]
    want = {ly: (backend.k_pool[ly][src].clone(), backend.v_pool[ly][src].clone())
            for ly in range(N_LAYERS)}
    for layer in range(N_LAYERS):                # clobber the sources
        backend.k_pool[layer][[8, 9, 10, 11]] = 0
        backend.v_pool[layer][[8, 9, 10, 11]] = 0
    sp.restore(4, [20, 21, 22, 23])
    for layer in range(N_LAYERS):
        assert torch.equal(backend.k_pool[layer][[20, 21, 22, 23]], want[layer][0])
        assert torch.equal(backend.v_pool[layer][[20, 21, 22, 23]], want[layer][1])
    # ranged restore: stash blocks [1, 3) only, into other blocks
    sp.restore(4, [30, 31], first_block=1)
    for layer in range(N_LAYERS):
        assert torch.equal(backend.k_pool[layer][[30, 31]], want[layer][0][1:3])
    sp.drop(4)
    sp.drop(1)
    sp.drop(3)
    assert sp.slab_free_blocks == 10


def test_slab_full_raises_swap_space_full(model):
    from serving.scheduler.preemption import SwapSpaceFull

    _, sp = _slab_space(model, slab_blocks=4)
    sp.stash(1, [0, 1, 2])
    with pytest.raises(SwapSpaceFull):
        sp.stash(2, [3, 4])
    assert sp.slab_free_blocks == 1, "a failed stash must not leak rows"


def test_offload_through_the_slab_is_identical(model, reference):
    from serving.scheduler.preemption import KVSwapSpace

    st = RecordingStack(model, Retention.OFFLOAD)
    ex = st.sched.executor
    ex._swap = KVSwapSpace(ex.backend, slab_blocks=64)
    st.sched.config.swap_space_bytes = 64 * ex._swap.bytes_for(1)
    assert drive(st, 1.0) == reference
    r = stats(st)
    assert r["offload_blocks_in"] > 0 and r["resume_full_hits"] == r["resumes"]
    assert ex._swap.slab_peak_used > 0, "the offloads did not go through the slab"
    assert ex._swap.slab_free_blocks == 64, "slab rows leaked"


def test_slow_step_trace_records_offload_steps(model, reference):
    st = RecordingStack(model, Retention.OFFLOAD)
    st.sched.config.slow_step_ms = 0.0          # keep every step
    assert drive(st, 1.0) == reference
    steps = list(st.sched.slow_steps)
    assert steps and st.sched.slow_step_count >= len(steps)
    keys = {"total_ms", "schedule_ms", "execute_ms", "swap_out_blocks", "swap_in_blocks",
            "swap_out_ms", "swap_in_ms", "n_prefill", "n_decode", "tokens"}
    assert keys | {"gc_ms", "reserved_delta_mb"} <= set(steps[0])
    assert any(s["swap_out_blocks"] > 0 for s in steps), "offload steps were not traced"
    assert any(s["swap_in_blocks"] > 0 for s in steps), "restore steps were not traced"
    snap = st.sched.snapshot()
    assert snap["slow_step_count"] == st.sched.slow_step_count


def test_slow_step_trace_is_quiet_by_default(model, reference):
    st = RecordingStack(model, Retention.OFFLOAD)
    assert drive(st, 1.0) == reference
    assert st.sched.slow_step_count == 0        # a CPU toy step is far below 250 ms
