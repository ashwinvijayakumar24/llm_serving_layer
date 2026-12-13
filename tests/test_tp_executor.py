"""
Phase 1A on CPU: the TP executor behind the real scheduler.

Two gloo processes stand in for two GPUs. Same scheduler, same workload, one
change — the executor — and the greedy output must match tp=1, including when
the pool is tight enough to force SWAP preemption (so swap-out/in ops replay on
both ranks' KV shards in the same order).

    python3 -m pytest tests/test_tp_executor.py -q
"""

from __future__ import annotations

from serving.executor.tp import FrozenBlocks, TPExecutor, WirePlan
from serving.memory.allocator import BlockAllocator
from serving.memory.block_table import SequenceBlocks
from serving.scheduler.preemption import PreemptionPolicy
from serving.scheduler.scheduler import Request, Scheduler, SchedulerConfig
from tests.test_llama_serving import ckpt  # noqa: F401  (fixture)

BLOCK = 4
PROMPTS = {
    "a": [5, 17, 42, 9, 100, 3, 77, 11, 12],
    "b": [250, 1, 2],
    "c": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 99],
    "d": [30, 31, 32, 33, 34],
}


def _run(root, tp: int, num_blocks: int, **cfg):
    ex = TPExecutor(str(root), tp, devices=["cpu"] * tp, backend_kind="paged_torch",
                    num_blocks=num_blocks, block_size=BLOCK, reduce_in_fp32=True)
    try:
        alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK)
        sched = Scheduler(None, None, alloc, SchedulerConfig(max_batch_size=4, **cfg),
                          executor=ex)
        for rid, ids in PROMPTS.items():
            sched.add_request(Request(request_id=rid, prompt_ids=list(ids), max_tokens=12,
                                      ignore_eos=True))
        sched.run_until_idle(4000)
        out = {r.request_id: list(r.output_ids) for r in sched.finished}
        return out, sched.preemption.total, dict(ex.stats), ex.parallel.stats.copy()
    finally:
        ex.shutdown()


def test_frozen_blocks_give_identical_slots():
    alloc = BlockAllocator(num_blocks=16, block_size=BLOCK)
    s = SequenceBlocks(alloc, seq_id=3)
    s.append(11)
    f = FrozenBlocks(3, BLOCK, s.block_ids, s.num_tokens)
    assert f.slots_for_new_tokens(5) == s.slots_for_new_tokens(5)
    assert f.last_page_len() == s.last_page_len()


def test_tp2_scheduler_output_matches_tp1(ckpt):  # noqa: F811
    root, _ = ckpt
    ref, _, _, _ = _run(root, 1, 128)
    got, _, stats, coll = _run(root, 2, 128)
    assert got == ref
    assert stats["steps"] > 0 and coll["all_reduce"] > 0


def test_tp2_swap_preemption_matches_tp1_roomy(ckpt):  # noqa: F811
    root, _ = ckpt
    ref, n_ref, _, _ = _run(root, 1, 128)
    got, n, _, _ = _run(root, 2, 10, preemption_policy=PreemptionPolicy.SWAP)
    assert n_ref == 0 and n > 0, "tight pool did not preempt; test proves nothing"
    assert got == ref


def test_wire_plan_roundtrips_through_pickle():
    import pickle

    from serving.scheduler.output import ReleaseSwap, SwapOut

    p = WirePlan(step=3, page_size=4, ops=[SwapOut(1, (2, 3)), ReleaseSwap(1)])
    q = pickle.loads(pickle.dumps(p))
    assert q.ops == p.ops and q.step == 3
