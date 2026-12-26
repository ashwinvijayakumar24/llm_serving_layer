"""
The image cache inside the scheduler (milestone M5), on CPU.

Covers the plan's correctness tests that a fake model can decide:

  7   cache on and off give the same tokens; the same image reuses, a
      different image never does
  8   200 randomized requests over 10 images and 5 questions: every answer
      equals a clean run with all caches off, with every cache on
  10  the byte budget is never exceeded, pinned entries survive, and an
      evicted image re-encodes to the same vectors
  12  lazy mode: an encode skipped because the prefix cache covered the image,
      whose KV is then evicted, goes back through the encode queue

plus in-flight coalescing, owner hand-off, cancellation and the tile budget.
The GPU versions with the real model are in tests/test_mm_gpu.py.
"""

from __future__ import annotations

import random

import pytest
import torch

from serving.scheduler.encode_stage import ImageStatus
from serving.scheduler.scheduler import RequestState
from tests.mm_rig import (
    PER_TILE,
    FakeVision,
    Stack,
    TinyMMModel,
    image_key,
    image_prompt,
    make_image,
    pixels_for,
)
from tests.test_preemption import BLOCK, D_MODEL

ENTRY_BYTES = 3 * PER_TILE * D_MODEL * 8        # one 3-tile image, float64


@pytest.fixture(scope="module")
def model():
    return TinyMMModel()


def solo(model, prompt, images, max_tokens=12):
    """The clean answer: alone, every cache off, whole-prompt prefill."""
    st = Stack(model, max_prefill_tokens=4096)
    st.add("ref", prompt, images, max_tokens=max_tokens)
    out = st.run()["ref"]
    st.leak_check()
    return out


Q = [(10, 11, 12), (20, 21, 22, 23), (30, 31), (40, 41, 42, 43, 44), (50,)]


# ---------------------------------------------------------------------------
# hit, miss, pin
# ---------------------------------------------------------------------------


def test_second_request_for_an_image_hits_and_does_not_encode(model):
    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES)
    a = st.add("a", image_prompt(1, question=Q[0]), [make_image(1)])
    st.run()
    assert st.vision.calls == [3] and (a.mm.misses, a.mm.hits) == (1, 0)
    b = st.add("b", image_prompt(1, question=Q[1]), [make_image(1, with_pixels=False)])
    out = st.run()
    assert st.vision.calls == [3], "a cached image was encoded again"
    assert (b.mm.misses, b.mm.hits, b.mm.tiles_encoded) == (0, 1, 0)
    assert out["b"] == solo(model, image_prompt(1, question=Q[1]), [make_image(1)])
    s = st.image_cache.stats()
    assert (s.hits, s.misses, s.inserts, s.entries) == (1, 1, 1, 1)
    assert s.bytes_used == ENTRY_BYTES
    st.leak_check()


def test_entry_is_pinned_until_the_request_retires(model):
    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES)
    key = image_key(1)
    st.add("a", image_prompt(1), [make_image(1)], max_tokens=6)
    seen_pinned = False
    while st.sched.has_work:
        st.sched.step()
        if key in st.image_cache and st.sched.running:
            assert st.image_cache.is_pinned(key)
            assert st.image_cache.pinned_by(key) == {"a"}
            assert not st.image_cache.evict(key), "a pinned entry was evicted"
            seen_pinned = True
    assert seen_pinned
    assert not st.image_cache.is_pinned(key) and key in st.image_cache
    st.leak_check()


def test_cache_off_encodes_every_time_and_keeps_nothing(model):
    st = Stack(model, image_cache_bytes=0)
    for i in range(3):
        st.add(f"r{i}", image_prompt(1, question=Q[i]), [make_image(1)])
        st.run()
    assert st.vision.calls == [3, 3, 3]
    s = st.image_cache.stats()
    assert (s.entries, s.bytes_used, s.inserts, s.hits) == (0, 0, 0, 0)
    assert all(not r.image_vectors for r in st.sched.finished), "vectors kept after retire"
    st.leak_check()


@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("image_cache", [0, 10 * ENTRY_BYTES])
def test_caches_on_and_off_give_the_same_tokens(model, prefix_cache, image_cache):
    """Plan test 7: three requests, the same image twice and another once."""
    work = [("a1", 1, Q[0]), ("b", 2, Q[0]), ("a2", 1, Q[1])]
    want = {rid: solo(model, image_prompt(s, question=q), [make_image(s)])
            for rid, s, q in work}
    assert want["a1"] != want["b"]
    st = Stack(model, prefix_cache=prefix_cache, image_cache_bytes=image_cache)
    for rid, s, q in work:                                   # one at a time
        st.add(rid, image_prompt(s, question=q), [make_image(s)])
        st.run()
    assert {r.request_id: r.output_ids for r in st.sched.finished} == want
    st.leak_check()
    st = Stack(model, prefix_cache=prefix_cache, image_cache_bytes=image_cache)
    for rid, s, q in work:                                   # all together
        st.add(rid, image_prompt(s, question=q), [make_image(s)])
    assert st.run() == want
    st.leak_check()


# ---------------------------------------------------------------------------
# plan test 8: randomized
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", [
    dict(prefix_cache=True, image_cache_bytes=4 * ENTRY_BYTES),
    dict(prefix_cache=True, image_cache_bytes=4 * ENTRY_BYTES, lazy_image_encode=True,
         max_encode_tiles_per_step=4),
    dict(prefix_cache=True, image_cache_bytes=100 * ENTRY_BYTES, num_blocks=96),
    dict(prefix_cache=False, image_cache_bytes=2 * ENTRY_BYTES, max_encode_tiles_per_step=2),
])
def test_200_random_requests_match_the_all_caches_off_run(model, cfg):
    rng = random.Random(8)
    work = [(f"r{i}", rng.randrange(10), rng.randrange(5), rng.choice([3, 5, 8]))
            for i in range(200)]
    clean: dict[tuple[int, int, int], list[int]] = {}
    for _, img, q, n in work:
        if (img, q, n) not in clean:
            clean[(img, q, n)] = solo(model, image_prompt(img, question=Q[q]),
                                      [make_image(img)], max_tokens=n)

    cfg = dict(cfg)
    budget = cfg["image_cache_bytes"]
    st = Stack(model, max_batch_size=6, max_prefill_tokens=24, **cfg)
    pending = list(work)
    peak = 0
    while pending or st.sched.has_work:
        for _ in range(rng.randrange(0, 4)):                 # ragged arrivals
            if pending:
                rid, img, q, n = pending.pop(0)
                # Pixels are withheld half the time; the scheduler asks when it needs them.
                with_pixels = rng.random() < 0.5
                st.add(rid, image_prompt(img, question=Q[q]),
                       [make_image(img, with_pixels=with_pixels)], max_tokens=n,
                       on_need_pixels=lambda req, im, s=img: st.sched.provide_pixels(
                           req.request_id, im.key, pixels_for(s, im.n_tiles)))
        st.sched.step()
        peak = max(peak, st.image_cache.bytes_used)
        assert st.image_cache.bytes_used <= budget
    got = {r.request_id: list(r.output_ids) for r in st.sched.finished}
    assert len(got) == 200
    wrong = [rid for rid, img, q, n in work if got[rid] != clean[(img, q, n)]]
    assert not wrong, f"{len(wrong)} requests differ from the clean run: {wrong[:5]}"
    s = st.image_cache.stats()
    assert s.hits + s.coalesced > 0 and peak > 0
    assert st.vision.tiles < 200 * 3, "the caches avoided no encoding at all"
    st.leak_check()


# ---------------------------------------------------------------------------
# plan test 10: budget, eviction, re-encode
# ---------------------------------------------------------------------------


def test_budget_is_never_exceeded_and_eviction_then_reencode_is_identical(model):
    st = Stack(model, image_cache_bytes=2 * ENTRY_BYTES)
    first = {}
    for seed in (1, 2, 3):
        st.add(f"r{seed}", image_prompt(seed), [make_image(seed)])
        while st.sched.has_work:
            st.sched.step()
            assert st.image_cache.bytes_used <= 2 * ENTRY_BYTES
            if image_key(seed) in st.image_cache:
                first[seed] = st.image_cache.peek(image_key(seed)).clone()
    s = st.image_cache.stats()
    assert (s.entries, s.evictions, s.evicted_bytes) == (2, 1, ENTRY_BYTES)
    assert image_key(1) not in st.image_cache, "least recently used entry should have gone"

    out_before = st.sched.finished[0].output_ids
    st.add("again", image_prompt(1), [make_image(1)])
    st.run()
    assert st.vision.calls == [3, 3, 3, 3], "the evicted image was not re-encoded"
    assert torch.equal(st.image_cache.peek(image_key(1)), first[1])
    assert st.sched.finished[-1].output_ids == out_before
    st.leak_check()


def test_pinned_entries_survive_pressure_and_the_overflow_request_still_runs(model):
    """Budget for one image, two image requests alive at once: the second
    cannot be stored, keeps its own vectors, and both answers are right."""
    st = Stack(model, image_cache_bytes=ENTRY_BYTES)
    want = {f"r{s}": solo(model, image_prompt(s), [make_image(s)]) for s in (1, 2)}
    st.add("r1", image_prompt(1), [make_image(1)])
    st.add("r2", image_prompt(2), [make_image(2)])
    while st.sched.has_work:
        st.sched.step()
        assert st.image_cache.bytes_used <= ENTRY_BYTES
        st.image_cache.check_invariants()
    assert {r.request_id: r.output_ids for r in st.sched.finished} == want
    s = st.image_cache.stats()
    assert s.rejected_pinned_full == 1 and s.entries == 1 and s.evictions == 0
    st.leak_check()


def test_an_image_larger_than_the_whole_budget_is_served_but_not_stored(model):
    st = Stack(model, image_cache_bytes=ENTRY_BYTES - 1)
    st.add("a", image_prompt(1), [make_image(1)])
    assert st.run()["a"] == solo(model, image_prompt(1), [make_image(1)])
    s = st.image_cache.stats()
    assert s.rejected_too_large == 1 and s.entries == 0
    st.leak_check()


# ---------------------------------------------------------------------------
# coalescing and hand-off
# ---------------------------------------------------------------------------


def test_concurrent_requests_for_one_image_encode_it_once(model):
    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES)
    reqs = [st.add(f"r{i}", image_prompt(1, question=Q[i]),
                   [make_image(1, with_pixels=(i == 0))]) for i in range(4)]
    out = st.run()
    assert st.vision.calls == [3]
    assert [r.mm.misses for r in reqs] == [1, 0, 0, 0]
    assert [r.mm.coalesced for r in reqs] == [0, 1, 1, 1]
    for i in range(4):
        assert out[f"r{i}"] == solo(model, image_prompt(1, question=Q[i]), [make_image(1)])
    assert st.image_cache.stats().coalesced == 3
    st.leak_check()


@pytest.mark.parametrize("heir_has_pixels", [True, False])
def test_owner_cancelled_mid_encode_hands_the_encode_to_a_waiter(model, heir_has_pixels):
    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES, max_encode_tiles_per_step=1)
    asked = []

    def need(req, im):
        asked.append(req.request_id)
        st.sched.provide_pixels(req.request_id, im.key, pixels_for(1, im.n_tiles))

    st.add("owner", image_prompt(1, question=Q[0]), [make_image(1)])
    heir = st.add("heir", image_prompt(1, question=Q[1]),
                  [make_image(1, with_pixels=heir_has_pixels)], on_need_pixels=need)
    st.sched.step()                                          # 1 of 3 tiles encoded
    assert st.vision.calls == [1] and heir.images[0].status is ImageStatus.WAITING
    assert st.sched.cancel("owner")
    out = st.run()
    assert out["heir"] == solo(model, image_prompt(1, question=Q[1]), [make_image(1)])
    # The job keeps the pixels the first owner brought (same key, so the same
    # bytes), so the heir is never asked for its own.
    assert asked == []
    # The tile the first owner finished is not encoded twice.
    assert st.vision.tiles == 3
    assert image_key(1) in st.image_cache and st.image_cache.stats().in_flight == 0
    # A third request now simply hits.
    st.add("late", image_prompt(1, question=Q[2]), [make_image(1, with_pixels=False)])
    st.run()
    assert st.vision.tiles == 3
    st.leak_check()


def test_cancel_while_encoding_with_nobody_waiting_frees_everything(model):
    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES, max_encode_tiles_per_step=1)
    req = st.add("a", image_prompt(1), [make_image(1)])
    st.sched.step()
    assert req.state is RequestState.ENCODING
    assert st.sched.cancel("a")
    st.sched.step()                       # cancellation is collected at a step boundary
    assert not st.sched.has_work and not st.sched.encode_stage.jobs
    s = st.image_cache.stats()
    assert (s.in_flight, s.entries, s.pinned_entries) == (0, 0, 0)
    assert req.images[0].pixel_values is None and not req.image_vectors
    st.leak_check()
    # The image is encodable afterwards.
    st.add("b", image_prompt(1), [make_image(1)])
    assert st.run()["b"] == solo(model, image_prompt(1), [make_image(1)])


def test_encoder_failure_fails_the_owner_and_its_waiters_cleanly(model):
    class Broken(FakeVision):
        def encode(self, pixel_values):
            raise RuntimeError("encoder fault")

    st = Stack(model, image_cache_bytes=10 * ENTRY_BYTES, vision=Broken())
    st.add("a", image_prompt(1), [make_image(1)])
    st.add("b", image_prompt(1, question=Q[1]), [make_image(1, with_pixels=False)])
    with pytest.raises(RuntimeError, match="encoder fault"):
        st.sched.step()


def test_tile_budget_is_respected_and_text_requests_keep_moving(model):
    st = Stack(model, max_encode_tiles_per_step=2)
    st.add("img", image_prompt(1, n_tiles=7), [make_image(1, n_tiles=7)], max_tokens=3)
    st.add("txt", [1, 2, 3, 4, 5], max_tokens=6)
    text_tokens_during_encode = 0
    while st.sched.has_work:
        st.sched.step()
        if st.sched.encoding:
            text_tokens_during_encode = len(st.sched.finished[0].output_ids) \
                if st.sched.finished else text_tokens_during_encode + 1
    assert st.vision.calls == [2, 2, 2, 1]
    assert text_tokens_during_encode > 0, "the text request stalled behind the encode"
    assert max(st.vision.calls) <= 2
    st.leak_check()


# ---------------------------------------------------------------------------
# plan test 12: lazy mode
# ---------------------------------------------------------------------------


# Two text tokens in front, so the image ends exactly on a block boundary
# (2 + 3 tiles x 6 = 20 = 5 blocks of 4) and cached blocks can cover all of it.
ALIGNED = dict(before=(1, 2))


def _warm(st, seed=1):
    st.add("warm", image_prompt(seed, question=Q[0], **ALIGNED), [make_image(seed)])
    st.run()
    return st.vision.tiles


def test_lazy_mode_skips_the_encode_when_cached_kv_covers_the_image(model):
    # Image cache off, so only the prefix cache can save the encode.
    st = Stack(model, prefix_cache=True, lazy_image_encode=True)
    tiles = _warm(st)
    prompt = image_prompt(1, question=Q[1], **ALIGNED)
    asked = []
    b = st.add("b", prompt, [make_image(1, with_pixels=False)],
               on_need_pixels=lambda req, im: asked.append(im.key))
    out = st.run()
    assert out["b"] == solo(model, prompt, [make_image(1)])
    assert st.vision.tiles == tiles and asked == [], "lazy mode encoded anyway"
    assert b.mm.lazy_skips == 1 and b.mm.tiles_encoded == 0
    last_image = max(i for i, t in enumerate(prompt) if t < 0)
    assert b.prefix_cached_tokens > last_image
    assert st.sched.encode_stage.snapshot()["lazy_skips_total"] == 1
    st.leak_check()


def test_lazy_mode_off_encodes_even_when_kv_is_cached(model):
    st = Stack(model, prefix_cache=True, lazy_image_encode=False)
    tiles = _warm(st)
    st.add("b", image_prompt(1, question=Q[1], **ALIGNED), [make_image(1)])
    st.run()
    assert st.vision.tiles == tiles + 3


@pytest.mark.parametrize("has_pixels", [True, False])
def test_lazy_skip_then_kv_evicted_goes_back_through_the_encode_queue(model, has_pixels):
    """Plan test 12. The skip is decided at arrival; the KV is evicted before
    admission; the request must be re-encoded and still answer correctly."""
    st = Stack(model, prefix_cache=True, lazy_image_encode=True)
    tiles = _warm(st)
    prompt = image_prompt(1, question=Q[1], **ALIGNED)
    asked = []

    def need(req, im):
        asked.append(req.request_id)
        st.sched.provide_pixels(req.request_id, im.key, pixels_for(1, im.n_tiles))

    b = st.add("b", prompt, [make_image(1, with_pixels=has_pixels)], on_need_pixels=need)
    assert b.images[0].status is ImageStatus.LAZY and b.mm.lazy_skips == 1
    st.prefix.clear()                                        # the covering KV is gone
    out = st.run()
    assert out["b"] == solo(model, prompt, [make_image(1)])
    assert st.vision.tiles == tiles + 3, "the image was not re-encoded"
    assert asked == ([] if has_pixels else ["b"])
    assert st.sched.encode_stage.snapshot()["lazy_requeues_total"] == 1
    assert b.mm.tiles_encoded == 3
    st.leak_check()


def test_cached_kv_that_stops_inside_the_image_does_not_count_as_covering_it(model):
    """With three text tokens in front, the image ends one position past the
    last whole cached block, so the encode is not skipped."""
    st = Stack(model, prefix_cache=True, lazy_image_encode=True)
    st.add("warm", image_prompt(1, question=Q[0]), [make_image(1)])
    st.run()
    prompt = image_prompt(1, question=Q[1])
    b = st.add("b", prompt, [make_image(1)])
    assert b.images[0].status is not ImageStatus.LAZY and b.mm.lazy_skips == 0
    assert st.run()["b"] == solo(model, prompt, [make_image(1)])
    assert st.vision.tiles == 6
    assert b.prefix_cached_tokens == 5 * BLOCK
    st.leak_check()


@pytest.mark.parametrize("drop_kv", [False, True])
def test_lazy_request_preempted_after_the_skip_recovers(model, drop_kv):
    """A lazily skipped request holds no vectors. Preempted by recompute, it
    resumes from the cached KV if that is still there, and re-encodes if not."""
    st = Stack(model, prefix_cache=True, lazy_image_encode=True)
    tiles = _warm(st)
    prompt = image_prompt(1, question=Q[1], **ALIGNED)
    want = solo(model, prompt, [make_image(1)], max_tokens=20)
    b = st.add("b", prompt, [make_image(1)], max_tokens=20)
    while len(b.output_ids) < 5:
        st.sched.step()
    assert b.state is RequestState.DECODE and not b.image_vectors
    st.sched._preempt(b)
    if drop_kv:
        st.prefix.clear()
    assert st.run()["b"] == want
    assert st.vision.tiles == tiles + (3 if drop_kv else 0)
    st.leak_check()
