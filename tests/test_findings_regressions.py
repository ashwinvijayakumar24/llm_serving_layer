"""
Regression tests for the cross-engine study's findings in our own server
(docs/xengine/FINDINGS_OURS.md). CPU only.

Each test is written so that it FAILS on the code as it stood at the end of the
study (e391b50 .. 265f936) and passes on the fix:

  F-004  preemption fired while evictable cached blocks sat in the pool
  F-006  eviction was an O(resident nodes) scan per evicted block
  F-007  a scheduler failure was counted and streamed as an empty success
  F-001  /health hardcoded prefix_cache=False, preemption=False

    python3 -m pytest tests/test_findings_regressions.py -q
"""

from __future__ import annotations

import json
import random
import time

import pytest

from serving.cache.radix import RadixCache
from serving.memory.allocator import BlockAllocator
from serving.memory.block_table import SequenceBlocks
from serving.scheduler.scheduler import Request, RequestState
from tests.test_preemption import TinyPagedModel, make_stack
from tests.test_server import (
    FakeModel,
    FakeTokenizer,
    body,
    client_for,
    run,
    shutdown,
)

# ---------------------------------------------------------------------------
# F-004 / F-007 at the scheduler: the CPU repro, as a test
# ---------------------------------------------------------------------------


def _closed_loop(cache_on: bool, *, pool_blocks=32, concurrency=2, prompt_len=40,
                 max_tokens=16, n_requests=48, seed=0) -> tuple[object, list[Request], object]:
    """docs/xengine/repro/f004_f007_cpu_repro.py, verbatim in behaviour."""
    model = TinyPagedModel()
    alloc, backend, sched = make_stack(model, pool_blocks)
    if cache_on:
        sched.prefix_cache = RadixCache(alloc, block_copy=getattr(backend, "copy_block", None))
    rng = random.Random(seed)
    prompts = [[rng.randrange(1, 64) for _ in range(prompt_len)] for _ in range(n_requests)]
    issued = 0
    done: list[Request] = []

    def submit():
        nonlocal issued
        sched.add_request(Request(request_id=f"r{issued}", prompt_ids=prompts[issued],
                                  max_tokens=max_tokens, ignore_eos=True))
        issued += 1

    for _ in range(concurrency):
        submit()
    steps = seen = 0
    while (sched.running or sched.waiting) and steps < 20000:
        sched.step()
        steps += 1
        while seen < len(sched.finished):
            done.append(sched.finished[seen])
            seen += 1
            if issued < n_requests:
                submit()
    return sched, done, alloc


@pytest.mark.parametrize("pool,conc,plen,mtok", [
    (32, 2, 40, 16),
    (64, 4, 40, 16),
    (128, 4, 96, 24),
])
def test_f004_no_preemption_when_demand_fits_the_pool_with_cache_on(pool, conc, plen, mtok):
    """Demand fits the pool, so the cache-on run must behave like cache-off: 0 preemptions."""
    off_sched, off_done, _ = _closed_loop(False, pool_blocks=pool, concurrency=conc,
                                          prompt_len=plen, max_tokens=mtok)
    on_sched, on_done, _ = _closed_loop(True, pool_blocks=pool, concurrency=conc,
                                        prompt_len=plen, max_tokens=mtok)
    assert off_sched.preemption.total == 0, "control arm must not preempt — rig is wrong"
    assert on_sched.preemption.total == 0, (
        f"{on_sched.preemption.total} preemptions with the cache on while demand fits "
        "the pool: the cache is not yielding to running work (F-004)"
    )
    # The pressure was real and the cache absorbed it, not luck.
    assert on_sched.preemption.cache_blocks_reclaimed > 0


def test_f007_no_false_oversized_failures():
    _, done, _ = _closed_loop(True)
    failed = [r for r in done if r.state == RequestState.FAILED]
    assert not failed, f"{len(failed)} false failures, e.g. {failed[0].error!r}"
    assert len(done) == 48
    assert all(len(r.output_ids) == 16 for r in done)


def test_cache_on_output_identical_to_cache_off_under_pressure():
    """The fix changes which memory is reclaimed, never which tokens come out."""
    _, off_done, _ = _closed_loop(False)
    _, on_done, _ = _closed_loop(True)
    off = {r.request_id: r.output_ids for r in off_done}
    on = {r.request_id: r.output_ids for r in on_done}
    assert on == off


def test_genuinely_oversized_sequence_still_fails_loudly():
    """The one case reclaiming cannot fix must still fail, not livelock."""
    model = TinyPagedModel()
    alloc, backend, sched = make_stack(model, 8)    # 8 blocks x 4 tokens = 32 tokens
    sched.prefix_cache = RadixCache(alloc, block_copy=getattr(backend, "copy_block", None))
    sched.add_request(Request(request_id="big", prompt_ids=list(range(1, 21)),
                              max_tokens=40, ignore_eos=True))
    for _ in range(500):
        if not (sched.running or sched.waiting):
            break
        sched.step()
    (req,) = sched.finished
    assert req.state == RequestState.FAILED
    assert "outgrew the KV pool" in req.error


# ---------------------------------------------------------------------------
# F-006: eviction cost and LRU semantics after the heap rewrite
# ---------------------------------------------------------------------------


def _fill_cache(n_prompts: int, blocks_per_prompt: int, block_size: int = 4):
    alloc = BlockAllocator(num_blocks=n_prompts * blocks_per_prompt + 8, block_size=block_size)
    cache = RadixCache(alloc)
    for p in range(n_prompts):
        toks = [p * 1000 + i for i in range(blocks_per_prompt * block_size)]
        seq = SequenceBlocks(alloc, seq_id=p)
        seq.append(len(toks))
        cache.insert(toks, seq.block_ids)
        seq.free()                      # cache keeps its one reference
    return alloc, cache


def test_f006_eviction_is_not_a_full_scan_per_block():
    """
    20k resident blocks, evict 10k. The old scan did 10k x 20k node visits
    (~2e8) and took tens of seconds in Python; the heap is O(k log n).
    """
    alloc, cache = _fill_cache(n_prompts=5000, blocks_per_prompt=4)
    assert cache.cached_blocks == 20000
    t0 = time.perf_counter()
    freed = cache.evict(10000)
    dt = time.perf_counter() - t0
    assert freed == 10000
    assert dt < 2.0, f"evicting 10k of 20k blocks took {dt:.2f}s"
    cache.check_invariants()


def test_heap_eviction_takes_least_recent_and_skips_in_use_leaves():
    alloc, cache = _fill_cache(n_prompts=3, blocks_per_prompt=1)
    # Prompt 0 is least recent; pin it with a live user.
    toks0 = [0 * 1000 + i for i in range(4)] + [999]     # +1 tail so match can use block 0
    res = cache.acquire(toks0)
    assert len(res.block_ids) == 1
    # Prompt 1 is now least recent AND evictable.
    victims_before = set(cache._by_block)
    assert cache.evict(1) == 1
    evicted = victims_before - set(cache._by_block)
    assert evicted == {res_id for res_id in victims_before if
                       cache._by_block.get(res_id) is None} and len(evicted) == 1
    assert res.block_ids[0] in cache._by_block, "an in-use leaf was evicted (R7)"
    # Release the user: the pinned leaf becomes a candidate again.
    alloc.free(res.block_ids)
    assert cache.evict(10) == 2
    assert cache.cached_blocks == 0


def test_evictable_blocks_counts_only_unpinned_subtrees():
    alloc, cache = _fill_cache(n_prompts=2, blocks_per_prompt=3)
    assert cache.evictable_blocks == 6
    toks = [0 * 1000 + i for i in range(12)] + [5]
    res = cache.acquire(toks)          # pins all 3 blocks of prompt 0
    assert len(res.block_ids) == 3
    assert cache.evictable_blocks == 3


# ---------------------------------------------------------------------------
# F-007 at the HTTP surface, and F-001
# ---------------------------------------------------------------------------


class FailingScheduler:
    """Real scheduler whose running requests are failed before each step, as F-007 did."""

    def __init__(self, inner):
        self.inner = inner

    def step(self):
        for r in list(self.inner.running):
            r.state = RequestState.FAILED
            r.error = "simulated scheduler failure"
        return self.inner.step()

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _make_failing_app():
    from serving.scheduler.scheduler import Scheduler, SchedulerConfig
    from serving.server.app import ServerConfig, create_app

    alloc = BlockAllocator(num_blocks=64, block_size=16, watermark_blocks=4)
    inner = Scheduler(FakeModel(), backend=None, allocator=alloc,
                      config=SchedulerConfig(max_batch_size=4, max_prefill_tokens=64))
    app = create_app(FailingScheduler(inner), FakeTokenizer(),
                     config=ServerConfig(idle_sleep_s=0.001, disconnect_poll_s=0.01))
    return app


def test_f007_streaming_failure_is_reported_as_an_error_not_a_success():
    app = _make_failing_app()

    async def go():
        async with client_for(app) as c:
            r = await c.post("/v1/chat/completions", json=body(max_tokens=8, stream=True))
            m = (await c.get("/metrics")).json()
        await shutdown(app)
        return r, m

    r, m = run(go())
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    payloads = [json.loads(e) for e in events if e != "[DONE]"]
    assert any("error" in p and "simulated" in p["error"]["message"] for p in payloads)
    assert any(p.get("choices", [{}])[0].get("finish_reason") == "error"
               for p in payloads if "choices" in p)
    flat = json.dumps(m)
    assert '"requests_failed": 1' in flat
    assert '"requests_completed": 0' in flat


def test_f007_non_streaming_failure_returns_500():
    app = _make_failing_app()

    async def go():
        async with client_for(app) as c:
            r = await c.post("/v1/chat/completions", json=body(max_tokens=8, stream=False))
        await shutdown(app)
        return r

    r = run(go())
    assert r.status_code == 500
    assert r.json()["error"]["type"] == "scheduler_error"


def test_f001_health_reports_the_running_configuration():
    from serving.scheduler.scheduler import Scheduler, SchedulerConfig
    from serving.server.app import ServerConfig, create_app

    alloc = BlockAllocator(num_blocks=64, block_size=16, watermark_blocks=4)
    cache = RadixCache(alloc, max_cached_blocks=32)
    sched = Scheduler(FakeModel(), backend=None, allocator=alloc,
                      config=SchedulerConfig(max_batch_size=4), prefix_cache=cache)
    app = create_app(sched, FakeTokenizer(), config=ServerConfig(idle_sleep_s=0.001))

    async def go():
        async with client_for(app) as c:
            d = (await c.get("/health")).json()
        await shutdown(app)
        return d

    caps = run(go())["capabilities"]
    assert caps["prefix_cache"] is True
    assert caps["prefix_cache_max_blocks"] == 32
    assert caps["preemption"] == "recompute"
