"""
The encode-ahead bound (`SchedulerConfig.max_encode_ahead_tokens`).

The encoder is not limited by KV blocks, so without a bound it encodes for
every queued request and the vectors sit on the device until prefill reaches
them. Under overload that grew until a replica ran out of memory
(docs/vlm/FINDINGS.md V-036). These tests pin three things: the bound holds,
it never changes an output, and it cannot stall a request.
"""

from __future__ import annotations

import pytest

from tests.mm_rig import PER_TILE, Stack, TinyMMModel, image_prompt, make_image

N_TILES = 3
IMAGE_TOKENS = N_TILES * PER_TILE          # 15 rows per image


@pytest.fixture(scope="module")
def model():
    return TinyMMModel()


def _load(st: Stack, n: int, *, n_tiles: int = N_TILES, max_tokens: int = 24) -> None:
    for i in range(n):
        st.add(f"r{i}", image_prompt(i, n_tiles), images=[make_image(i, n_tiles)],
               max_tokens=max_tokens)


def _run_tracking_peak(st: Stack, max_steps: int = 20_000) -> int:
    """Step to idle; return the most image tokens ever held ahead of prefill."""
    peak = steps = 0
    while st.sched.has_work:
        st.sched.step()
        peak = max(peak, st.sched.encode_stage.ahead_tokens())
        steps += 1
        assert steps < max_steps, "scheduler did not go idle"
    return peak


def _outputs(st: Stack) -> dict[str, list[int]]:
    return {r.request_id: list(r.output_ids) for r in st.sched.finished}


# A pool this small admits two or three requests at a time, so most of the 24
# requests queue: the situation in which the encoder used to run ahead.
OVERLOAD = dict(num_blocks=24, max_batch_size=4)


def test_without_a_bound_the_encoder_runs_ahead_of_prefill(model):
    st = Stack(model, **OVERLOAD)
    _load(st, 24)
    peak = _run_tracking_peak(st)
    # Nearly every queued request held its vectors at once.
    assert peak >= 18 * IMAGE_TOKENS
    st.leak_check()


@pytest.mark.parametrize("image_cache_bytes", [0, 1 << 20])
@pytest.mark.parametrize("tile_cap", [0, 2])
def test_the_bound_holds_and_outputs_do_not_change(model, image_cache_bytes, tile_cap):
    free = Stack(model, **OVERLOAD)
    _load(free, 24)
    _run_tracking_peak(free)

    bound = 4 * IMAGE_TOKENS
    st = Stack(model, image_cache_bytes=image_cache_bytes, max_encode_ahead_tokens=bound,
               max_encode_tiles_per_step=tile_cap, **OVERLOAD)
    _load(st, 24)
    peak = _run_tracking_peak(st)

    # The check runs before a request's encode starts, so the encoder itself
    # overshoots by at most one request. Requests preempted out of the running
    # batch come back to the queue with their vectors; the encoder cannot
    # prevent that, and there are at most a batch of them.
    assert peak <= bound + IMAGE_TOKENS * (1 + OVERLOAD["max_batch_size"])
    assert peak < 12 * IMAGE_TOKENS          # the unbounded run holds 18 or more
    assert st.sched.encode_stage.stats["ahead_deferrals"] > 0
    assert _outputs(st) == _outputs(free)
    assert len(st.sched.finished) == 24
    st.leak_check()


def test_a_request_larger_than_the_bound_still_completes(model):
    solo = Stack(model)
    solo.add("big", image_prompt(7, 6), images=[make_image(7, 6)])
    want = solo.run()["big"]

    st = Stack(model, max_encode_ahead_tokens=1, max_encode_tiles_per_step=1, **OVERLOAD)
    _load(st, 6)
    st.add("big", image_prompt(7, 6), images=[make_image(7, 6)])
    _run_tracking_peak(st)
    assert _outputs(st)["big"] == want
    assert len(st.sched.finished) == 7
    st.leak_check()


def test_a_request_with_two_images_is_not_held_between_them(model):
    def two(st: Stack, rid: str, a: int, b: int) -> None:
        prompt = image_prompt(a) + image_prompt(b, before=(4,), question=(13, 14))
        st.add(rid, prompt, images=[make_image(a), make_image(b)])

    solo = Stack(model)
    two(solo, "pair", 50, 51)
    want = solo.run()["pair"]

    # Bound of one row: after the pair's first image is encoded the bound is
    # exceeded by the pair itself. Its second image must still be encoded.
    st = Stack(model, max_encode_ahead_tokens=1, max_encode_tiles_per_step=N_TILES,
               **OVERLOAD)
    two(st, "pair", 50, 51)
    _load(st, 6)
    _run_tracking_peak(st)
    assert _outputs(st)["pair"] == want
    assert len(st.sched.finished) == 7
    st.leak_check()


def test_text_requests_are_not_held_back_by_the_bound(model):
    st = Stack(model, max_encode_ahead_tokens=1, **OVERLOAD)
    _load(st, 6)
    st.add("text", [1, 2, 3, 4, 5, 6], max_tokens=8)
    _run_tracking_peak(st)
    assert len(_outputs(st)["text"]) == 8
    st.leak_check()


def test_metrics_report_the_bound(model):
    st = Stack(model, max_encode_ahead_tokens=4 * IMAGE_TOKENS, **OVERLOAD)
    _load(st, 12)
    _run_tracking_peak(st)
    snap = st.sched.encode_stage.snapshot()
    assert snap["max_encode_ahead_tokens"] == 4 * IMAGE_TOKENS
    assert snap["encode_ahead_deferrals_total"] > 0
