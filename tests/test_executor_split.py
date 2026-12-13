"""
Phase 0.2: the scheduler emits a plan, the executor replays it.

What these tests pin down is the ORDERING RULE in serving/scheduler/output.py:
block ops are replayed in issue order and before the forward pass, so a swap-out
always captures the victim's KV even when the victim's blocks are handed to
another sequence later in the same step. The end-to-end bit-identity tests in
tests/test_preemption.py already cover the outcome; these cover the mechanism,
so a regression points at the cause rather than at "output differs".

    python3 -m pytest tests/test_executor_split.py -q
"""

from __future__ import annotations

import torch

from serving.executor.uniproc import UniprocExecutor
from serving.scheduler.output import ReleaseSwap, SchedulerOutput, SwapIn, SwapOut
from serving.scheduler.preemption import PreemptionPolicy
from serving.scheduler.scheduler import Request
from tests.test_preemption import PROMPTS, TIGHT, TinyPagedModel, make_stack


class RecordingExecutor(UniprocExecutor):
    """
    Real executor that, for every SwapOut, snapshots the victim's blocks BEFORE
    anything in the step runs and compares them with what was stashed.
    """

    def __init__(self, model, backend):
        super().__init__(model, backend)
        self.plans: list[SchedulerOutput] = []
        self.checked_swap_outs = 0
        self.reused_in_same_step = 0

    def _snap(self, block_ids):
        idx = torch.as_tensor(list(block_ids), dtype=torch.long)
        return [self.backend.k_pool[layer][idx].clone()
                for layer in range(self.backend.num_layers)]

    def execute(self, out):
        self.plans.append(out)
        before = {op.key: self._snap(op.block_ids) for op in out.ops if isinstance(op, SwapOut)}
        written_this_step = {b for s in out.seqs for b in s.blocks.block_ids}
        for op in out.ops:
            if isinstance(op, SwapOut) and written_this_step & set(op.block_ids):
                self.reused_in_same_step += 1
        result = super().execute(out)
        for key, snap in before.items():
            k_host, _ = self._swap._stash[key]
            for layer, expected in enumerate(snap):
                assert torch.equal(k_host[layer], expected), (
                    f"swap key {key}: stashed KV differs from the victim's KV at "
                    "plan time — the copy ran after something overwrote the blocks"
                )
            self.checked_swap_outs += 1
        return result


def _swap_stack():
    model = TinyPagedModel()
    alloc, backend, sched = make_stack(model, TIGHT, preemption_policy=PreemptionPolicy.SWAP)
    sched.executor = RecordingExecutor(model, backend)
    return alloc, sched


def test_swap_out_captures_victim_kv_even_when_blocks_are_reused_in_the_same_step():
    _, sched = _swap_stack()
    for rid, ids in PROMPTS.items():
        sched.add_request(Request(request_id=rid, prompt_ids=list(ids),
                                  max_tokens=24, ignore_eos=True))
    sched.run_until_idle(4000)
    ex = sched.executor
    assert ex.checked_swap_outs > 0, "the rig never swapped — test proves nothing"
    # The dangerous case must actually occur, or the ordering rule is untested.
    assert ex.reused_in_same_step > 0, "no step reused a swapped-out block"


def test_ops_are_in_issue_order_and_swap_in_precedes_its_release():
    _, sched = _swap_stack()
    for rid, ids in PROMPTS.items():
        sched.add_request(Request(request_id=rid, prompt_ids=list(ids),
                                  max_tokens=24, ignore_eos=True))
    sched.run_until_idle(4000)
    seen_in, released = set(), set()
    for plan in sched.executor.plans:
        for op in plan.ops:
            if isinstance(op, SwapIn):
                assert op.key not in released, "restore after release"
                seen_in.add(op.key)
            elif isinstance(op, ReleaseSwap):
                released.add(op.key)
    assert seen_in and seen_in <= released
    assert sched.executor._swap.num_stashed == 0, "host copies leaked in the executor"


def test_release_issued_between_steps_is_flushed_by_the_next_plan():
    """A cancel of a swapped request happens outside step(); its release must still execute."""
    _, sched = _swap_stack()
    for rid, ids in PROMPTS.items():
        sched.add_request(Request(request_id=rid, prompt_ids=list(ids),
                                  max_tokens=60, ignore_eos=True))
    for _ in range(400):
        sched.step()
        if sched.swapped:
            break
    victim = sched.swapped[0]
    key = victim.swap_handle.key
    assert key in sched.executor._swap._stash
    sched.cancel(victim.request_id)
    sched.step()
    assert key not in sched.executor._swap._stash, "cancelled request's host copy was never dropped"


def test_scheduler_never_calls_the_model_directly():
    """Every forward goes through the executor: the property TP depends on."""
    model = TinyPagedModel()
    _, backend, sched = make_stack(model, 512)
    plans = {"forward": 0}
    model_calls = {"n": 0}
    real_execute = sched.executor.execute
    real_forward = model.forward_varlen

    def counting_execute(out):
        plans["forward"] += 1 if out.has_forward else 0
        return real_execute(out)

    def counting_forward(*a, **k):
        model_calls["n"] += 1
        return real_forward(*a, **k)

    sched.executor.execute = counting_execute
    model.forward_varlen = counting_forward
    for rid, ids in PROMPTS.items():
        sched.add_request(Request(request_id=rid, prompt_ids=list(ids),
                                  max_tokens=8, ignore_eos=True))
    sched.run_until_idle(1000)
    assert plans["forward"] > 0
    assert model_calls["n"] == plans["forward"], "a forward pass bypassed the executor"
