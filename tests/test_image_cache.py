"""
Encoded-image cache, on CPU (plan section 3.5; isolation test 10 at unit level).

The failure this file exists to catch is the quiet one: a cache that hands
request B the vectors of request A's image. Nothing raises and the output stays
fluent. So the vectors here are not interchangeable zeros. `vec(seed)` fills a
tensor from a seeded generator, which makes "these are the vectors for THIS
image" an assertable fact, and makes "evicted then re-encoded gives identical
vectors" a real comparison rather than a shape check.

Keys are plain ints. Deriving them from bytes, model revision and processor
settings is `serving/multimodal/hashing.py`'s job and is tested there.

    python3 -m pytest tests/test_image_cache.py -q
"""

from __future__ import annotations

import random

import pytest
import torch

from serving.multimodal.image_cache import (
    DEFAULT_BUDGET_BYTES,
    Completion,
    Handoff,
    ImageCache,
    ImageCacheStats,
    LookupStatus,
)

HIDDEN = 2048
ROWS = 8  # tokens per test image; a real image has 81 per tile
ENTRY = ROWS * HIDDEN * 2  # bytes of one fp16 test entry


def vec(seed: int, rows: int = ROWS) -> torch.Tensor:
    """Deterministic stand-in for the encoder: same seed, same vectors."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, HIDDEN, generator=gen).to(torch.float16)


def put(cache: ImageCache, key: int, rid: str, rows: int = ROWS) -> Completion:
    """Miss, encode, complete. The 'encoder' is `vec(key)`."""
    look = cache.acquire(key, rid)
    assert look.status is LookupStatus.MISS
    done = cache.complete(key, vec(key, rows))
    cache.check_invariants()
    return done


def cache_of(n_entries: float) -> ImageCache:
    return ImageCache(budget_bytes=int(n_entries * ENTRY))


# --------------------------------------------------------------------- basics


def test_default_budget_is_two_gib():
    assert DEFAULT_BUDGET_BYTES == 2 * 1024**3
    assert ImageCache().budget_bytes == DEFAULT_BUDGET_BYTES
    assert ImageCache().enabled


def test_negative_budget_rejected():
    with pytest.raises(ValueError):
        ImageCache(budget_bytes=-1)


def test_miss_then_hit_returns_the_stored_tensor():
    cache = cache_of(4)
    look = cache.acquire(1, "a")
    assert look.status is LookupStatus.MISS and look.must_encode and look.vectors is None
    assert cache.is_in_flight(1) and 1 not in cache

    v = vec(1)
    done = cache.complete(1, v)
    assert done.stored and done.reason is None
    assert done.vectors is v
    assert done.waiters == ("a",)
    assert 1 in cache and not cache.is_in_flight(1)

    hit = cache.acquire(1, "b")
    assert hit.status is LookupStatus.HIT and hit.hit and not hit.must_encode
    assert hit.vectors is v  # stored by reference, no copy
    assert cache.pinned_by(1) == {"a", "b"}
    cache.check_invariants()


def test_byte_accounting_is_numel_times_element_size():
    cache = cache_of(10)
    put(cache, 1, "a", rows=8)
    put(cache, 2, "a", rows=3)
    assert cache.bytes_used == (8 + 3) * HIDDEN * 2
    assert len(cache) == 2
    s = cache.stats()
    assert s.bytes_used == cache.bytes_used and s.entries == 2


def test_real_image_size_matches_the_plan():
    """A 4:3 image is 13 tiles x 81 tokens x 2048 x 2 bytes = 4.3 MB."""
    cache = ImageCache()
    cache.acquire(1, "a")
    cache.complete(1, torch.zeros(13 * 81, HIDDEN, dtype=torch.float16))
    assert cache.bytes_used == 13 * 81 * HIDDEN * 2 == 4_313_088


def test_stored_tensor_is_detached_and_keeps_device():
    cache = cache_of(4)
    cache.acquire(1, "a")
    v = vec(1).requires_grad_(True)
    done = cache.complete(1, v)
    assert not done.vectors.requires_grad
    assert done.vectors.device == v.device
    assert torch.equal(done.vectors, v.detach())


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(ROWS, HIDDEN, dtype=torch.float32),  # wrong dtype
        torch.zeros(HIDDEN, dtype=torch.float16),  # 1-D
        torch.zeros(2, ROWS, HIDDEN, dtype=torch.float16),  # 3-D
        torch.zeros(0, HIDDEN, dtype=torch.float16),  # empty
    ],
)
def test_malformed_vectors_raise_and_leave_state_alone(bad):
    cache = cache_of(4)
    cache.acquire(1, "a")
    with pytest.raises(ValueError):
        cache.complete(1, bad)
    assert cache.is_in_flight(1) and len(cache) == 0
    cache.check_invariants()


def test_non_tensor_raises_type_error():
    cache = cache_of(4)
    cache.acquire(1, "a")
    with pytest.raises(TypeError):
        cache.complete(1, [[0.0]])  # type: ignore[arg-type]


def test_peek_touches_nothing():
    cache = cache_of(2)
    put(cache, 1, "a")
    put(cache, 2, "a")
    cache.release("a")
    before = cache.stats()
    assert torch.equal(cache.peek(1), vec(1))
    assert cache.peek(99) is None
    assert cache.stats() == before
    assert cache.keys() == [1, 2]  # 1 is still the oldest
    assert not cache.is_pinned(1)


# ------------------------------------------------------------------ isolation


def test_different_content_never_shares_an_entry():
    """Two images of the SAME shape under different keys stay separate."""
    cache = cache_of(8)
    put(cache, 0xA, "r1")
    put(cache, 0xB, "r2")
    a = cache.acquire(0xA, "r3").vectors
    b = cache.acquire(0xB, "r3").vectors
    assert a is not b
    assert torch.equal(a, vec(0xA)) and torch.equal(b, vec(0xB))
    assert not torch.equal(a, b)
    assert len(cache) == 2


def test_same_bytes_under_another_revision_or_processor_do_not_collide():
    """The hash folds model revision and processor settings into the key, so the
    same file under another `longest_edge` reaches the cache as a different int.
    Here: keys that differ in a single bit, including the top bit of 128."""
    cache = cache_of(8)
    base = 0x0123456789ABCDEF_0123456789ABCDEF
    other_rev = base ^ 1
    other_proc = base ^ (1 << 127)
    for i, key in enumerate((base, other_rev, other_proc)):
        cache.acquire(key, f"r{i}")
        cache.complete(key, vec(i))
    assert len(cache) == 3
    for i, key in enumerate((base, other_rev, other_proc)):
        look = cache.acquire(key, "reader")
        assert look.hit and torch.equal(look.vectors, vec(i))
    # A key that was never inserted is a miss even though a neighbour exists.
    assert cache.acquire(base ^ 2, "reader").status is LookupStatus.MISS


def test_full_128_bit_keys_are_not_truncated():
    cache = cache_of(8)
    low = 0xDEADBEEF
    high = (0xFEED << 112) | low  # same low 64 bits
    put(cache, low, "a")
    assert cache.acquire(high, "b").status is LookupStatus.MISS
    cache.complete(high, vec(7))
    assert torch.equal(cache.peek(low), vec(low))
    assert torch.equal(cache.peek(high), vec(7))


def test_same_shape_is_never_treated_as_same_image():
    cache = cache_of(8)
    put(cache, 1, "a")
    look = cache.acquire(2, "b")
    assert look.status is LookupStatus.MISS and look.vectors is None


def test_evicted_then_reencoded_gives_identical_vectors():
    """Plan isolation test 10, third clause."""
    cache = cache_of(2)
    put(cache, 1, "a")
    first = cache.peek(1).clone()
    cache.release("a")
    put(cache, 2, "b")
    put(cache, 3, "b")  # evicts 1
    assert 1 not in cache
    cache.release("b")

    look = cache.acquire(1, "c")
    assert look.status is LookupStatus.MISS  # really gone, not resurrected
    again = cache.complete(1, vec(1)).vectors
    assert torch.equal(again, first)
    # And the re-insert did not disturb whatever else is resident.
    for key in cache.keys():
        assert torch.equal(cache.peek(key), vec(key))


# ------------------------------------------------------------- LRU and budget


def test_lru_evicts_oldest_first():
    cache = cache_of(3)
    for key in (1, 2, 3):
        put(cache, key, "a")
    cache.release("a")
    put(cache, 4, "b")
    assert cache.keys() == [2, 3, 4]
    s = cache.stats()
    assert s.evictions == 1 and s.evicted_bytes == ENTRY


def test_hit_refreshes_recency():
    cache = cache_of(3)
    for key in (1, 2, 3):
        put(cache, key, "a")
    cache.release("a")
    assert cache.acquire(1, "b").hit
    cache.release("b")
    put(cache, 4, "c")
    assert cache.keys() == [3, 1, 4]  # 2 went, not 1


def test_unpin_and_pin_do_not_refresh_recency():
    """Retirement is not interest (same rule as the radix cache)."""
    cache = cache_of(3)
    for key in (1, 2, 3):
        put(cache, key, f"r{key}")
    cache.release("r2")
    cache.release("r3")
    cache.release("r1")  # 1 retires LAST but is still the oldest
    assert cache.pin(1, "x") and cache.unpin(1, "x")
    assert cache.keys() == [1, 2, 3]
    put(cache, 4, "b")
    assert 1 not in cache


def test_one_insert_can_evict_several_small_entries():
    cache = cache_of(4)
    for key in (1, 2, 3, 4):
        put(cache, key, "a", rows=ROWS)
    cache.release("a")
    put(cache, 5, "b", rows=3 * ROWS)
    assert cache.keys() == [4, 5]
    assert cache.bytes_used == 4 * ENTRY
    assert cache.stats().evictions == 3


def test_exact_fit_is_accepted():
    cache = cache_of(1)
    assert put(cache, 1, "a").stored
    assert cache.bytes_used == cache.budget_bytes


def test_entry_larger_than_whole_budget_is_refused_without_evicting():
    cache = cache_of(2)
    put(cache, 1, "a")
    put(cache, 2, "a")
    cache.release("a")
    cache.acquire(3, "b")
    big = vec(3, rows=2 * ROWS + 1)
    done = cache.complete(3, big)
    assert not done.stored and done.reason == "too_large"
    assert done.vectors is big  # the caller keeps its own tensor
    assert done.waiters == ("b",)
    assert cache.keys() == [1, 2]  # nothing was thrown away for a doomed insert
    assert not cache.is_in_flight(3)
    assert cache.pinned_by(3) == frozenset()
    s = cache.stats()
    assert s.rejected_too_large == 1 and s.evictions == 0 and s.inserts == 2
    cache.check_invariants()
    assert cache.release("b") == []  # no pin to drop, no error


def test_budget_exhausted_by_pinned_entries_refuses_insert():
    cache = cache_of(2)
    put(cache, 1, "a")
    put(cache, 2, "b")  # both pinned by live requests
    cache.acquire(3, "c")
    mine = vec(3)
    done = cache.complete(3, mine)
    assert not done.stored and done.reason == "pinned_full"
    assert done.vectors is mine and done.waiters == ("c",)
    assert cache.keys() == [1, 2]
    assert cache.stats().rejected_pinned_full == 1
    cache.check_invariants()

    # Once a pin goes away the same image fits.
    cache.release("a")
    assert put(cache, 3, "c").stored
    assert cache.keys() == [2, 3]


def test_partial_pinning_refuses_before_evicting_anything():
    """Budget 3. One pinned, two free. A 3-entry image cannot fit beside the
    pinned one, so the two free entries must survive the attempt."""
    cache = cache_of(3)
    put(cache, 1, "live")
    put(cache, 2, "x")
    put(cache, 3, "x")
    cache.release("x")
    cache.acquire(4, "y")
    done = cache.complete(4, vec(4, rows=3 * ROWS))
    assert not done.stored and done.reason == "pinned_full"
    assert cache.keys() == [1, 2, 3]
    assert cache.stats().evictions == 0


def test_refused_insert_still_reports_waiters():
    cache = cache_of(1)
    put(cache, 1, "live")
    cache.acquire(2, "a")
    assert cache.acquire(2, "b").status is LookupStatus.IN_FLIGHT
    done = cache.complete(2, vec(2))
    assert not done.stored
    assert done.waiters == ("a", "b")
    assert cache.pinned_by(2) == frozenset()


# --------------------------------------------------------------------- pinning


def test_pinned_entries_survive_eviction_pressure():
    """Plan isolation test 10, second clause."""
    cache = cache_of(3)
    put(cache, 1, "live")  # oldest AND pinned
    put(cache, 2, "x")
    put(cache, 3, "x")
    cache.release("x")
    for key in range(10, 30):
        put(cache, key, "churn")
        cache.release("churn")
        assert 1 in cache
        assert torch.equal(cache.peek(1), vec(1))
    assert cache.is_pinned(1)


def test_entry_pinned_by_two_requests_needs_both_released():
    cache = cache_of(1)
    put(cache, 1, "a")
    assert cache.acquire(1, "b").hit
    cache.release("a")
    assert cache.is_pinned(1) and not cache.evict(1)
    cache.acquire(2, "c")
    assert not cache.complete(2, vec(2)).stored
    cache.release("b")
    assert not cache.is_pinned(1)
    assert put(cache, 2, "c").stored and 1 not in cache


def test_same_request_pinning_same_image_twice_holds_one_pin():
    cache = cache_of(2)
    put(cache, 1, "a")
    assert cache.acquire(1, "a").hit  # the image appears twice in the prompt
    assert cache.pin(1, "a")
    assert cache.pinned_by(1) == {"a"}
    assert cache.bytes_pinned == ENTRY  # counted once
    assert cache.unpin(1, "a") is True  # ONE unpin drops it
    assert not cache.is_pinned(1) and cache.bytes_pinned == 0
    cache.check_invariants()


def test_double_unpin_is_a_noop():
    cache = cache_of(2)
    put(cache, 1, "a")
    assert cache.acquire(1, "b").hit
    assert cache.unpin(1, "a") is True
    assert cache.unpin(1, "a") is False
    assert cache.pinned_by(1) == {"b"}  # the second unpin did not take b's pin
    assert cache.bytes_pinned == ENTRY
    cache.check_invariants()


def test_unpin_of_unknown_key_or_request_is_a_noop():
    cache = cache_of(2)
    put(cache, 1, "a")
    assert cache.unpin(99, "a") is False
    assert cache.unpin(1, "stranger") is False
    assert cache.pinned_by(1) == {"a"}


def test_release_is_idempotent_and_accepts_unknown_requests():
    cache = cache_of(2)
    put(cache, 1, "a")
    put(cache, 2, "a")
    assert cache.release("a") == []
    assert cache.release("a") == []
    assert cache.release("never-seen") == []
    assert cache.bytes_pinned == 0 and cache.stats().pinned_entries == 0
    assert len(cache) == 2  # release unpins; it does not evict
    cache.check_invariants()


def test_pin_of_absent_key_returns_false():
    cache = cache_of(2)
    assert cache.pin(1, "a") is False
    cache.check_invariants()


def test_explicit_pin_protects_and_is_not_a_hit():
    cache = cache_of(1)
    put(cache, 1, "a")
    cache.release("a")
    hits = cache.stats().hits
    assert cache.pin(1, "b")
    assert cache.stats().hits == hits
    assert not cache.evict(1)


def test_bytes_pinned_tracks_pinned_entries_only():
    cache = cache_of(4)
    put(cache, 1, "a", rows=2)
    put(cache, 2, "b", rows=5)
    assert cache.bytes_pinned == 7 * HIDDEN * 2
    cache.release("a")
    assert cache.bytes_pinned == 5 * HIDDEN * 2
    assert cache.stats().pinned_entries == 1


def test_evict_and_clear_respect_pins():
    cache = cache_of(4)
    put(cache, 1, "live")
    put(cache, 2, "x")
    put(cache, 3, "x")
    cache.release("x")
    assert cache.evict(1) is False
    assert cache.evict(2) is True
    assert cache.evict(2) is False
    assert cache.clear() == 1
    assert cache.keys() == [1]
    assert cache.stats().evictions == 2
    cache.check_invariants()


# ------------------------------------------------------------------- in flight


def test_two_requests_for_one_image_trigger_one_encode():
    cache = cache_of(4)
    encodes = 0
    statuses = []
    for rid in ("a", "b", "c"):
        look = cache.acquire(1, rid)
        statuses.append(look.status)
        if look.must_encode:
            encodes += 1
        else:
            assert look.owner == "a" and look.vectors is None
    assert statuses == [LookupStatus.MISS, LookupStatus.IN_FLIGHT, LookupStatus.IN_FLIGHT]
    assert encodes == 1

    done = cache.complete(1, vec(1))
    assert done.stored and done.waiters == ("a", "b", "c")
    assert cache.pinned_by(1) == {"a", "b", "c"}  # nobody can lose it before use
    s = cache.stats()
    assert (s.misses, s.coalesced, s.hits, s.in_flight) == (1, 2, 0, 0)
    cache.check_invariants()


def test_attaching_twice_lists_the_waiter_once():
    cache = cache_of(4)
    cache.acquire(1, "a")
    cache.acquire(1, "b")
    cache.acquire(1, "b")
    cache.check_invariants()
    assert cache.complete(1, vec(1)).waiters == ("a", "b")


def test_owner_asking_again_does_not_wait_on_itself_twice():
    """One prompt, same image twice, not yet encoded."""
    cache = cache_of(4)
    assert cache.acquire(1, "a").must_encode
    again = cache.acquire(1, "a")
    assert again.status is LookupStatus.IN_FLIGHT and again.owner == "a"
    cache.check_invariants()
    assert cache.complete(1, vec(1)).waiters == ("a",)


def test_in_flight_keys_are_independent():
    cache = cache_of(4)
    assert cache.acquire(1, "a").must_encode
    assert cache.acquire(2, "b").must_encode  # different image: its own encode
    assert cache.stats().in_flight == 2
    assert cache.complete(2, vec(2)).waiters == ("b",)
    assert cache.is_in_flight(1) and 2 in cache


def test_owner_retiring_hands_the_encode_to_the_oldest_waiter():
    cache = cache_of(4)
    cache.acquire(1, "a")
    cache.acquire(1, "b")
    cache.acquire(1, "c")
    assert cache.release("a") == [Handoff(key=1, new_owner="b")]
    assert cache.is_in_flight(1)
    assert cache.acquire(1, "d").owner == "b"
    cache.check_invariants()
    done = cache.complete(1, vec(1))
    assert done.waiters == ("b", "c", "d")
    assert cache.pinned_by(1) == {"b", "c", "d"}


def test_owner_retiring_with_no_waiters_forgets_the_encode():
    cache = cache_of(4)
    cache.acquire(1, "a")
    assert cache.release("a") == []
    assert not cache.is_in_flight(1)
    assert cache.acquire(1, "b").must_encode  # a fresh miss, not a stuck wait


def test_waiter_retiring_is_detached_and_not_pinned_later():
    cache = cache_of(4)
    cache.acquire(1, "a")
    cache.acquire(1, "b")
    assert cache.release("b") == []
    done = cache.complete(1, vec(1))
    assert done.waiters == ("a",)
    assert cache.pinned_by(1) == {"a"}


def test_late_complete_after_everyone_retired_stores_unpinned():
    cache = cache_of(4)
    cache.acquire(1, "a")
    cache.release("a")
    done = cache.complete(1, vec(1))
    assert done.stored and done.waiters == ()
    assert 1 in cache and not cache.is_pinned(1)
    cache.check_invariants()


def test_complete_for_resident_key_keeps_the_resident_tensor():
    cache = cache_of(4)
    put(cache, 1, "a")
    resident = cache.peek(1)
    done = cache.complete(1, vec(1))  # no matching acquire
    assert done.stored and done.vectors is resident
    assert cache.bytes_used == ENTRY and cache.stats().inserts == 1
    cache.check_invariants()


def test_fail_returns_everyone_and_clears_the_state():
    cache = cache_of(4)
    cache.acquire(1, "a")
    cache.acquire(1, "b")
    assert cache.fail(1) == ("a", "b")
    assert cache.fail(1) == ()
    assert not cache.is_in_flight(1) and 1 not in cache
    assert cache.acquire(1, "b").must_encode  # retry starts a new encode
    cache.check_invariants()


def test_release_handles_pins_and_in_flight_together():
    cache = cache_of(4)
    put(cache, 1, "a")
    cache.acquire(2, "a")
    cache.acquire(2, "b")
    cache.acquire(3, "z")
    cache.acquire(3, "a")
    assert cache.release("a") == [Handoff(2, "b")]
    assert not cache.is_pinned(1)
    assert cache.complete(3, vec(3)).waiters == ("z",)
    cache.check_invariants()


# -------------------------------------------------------------------- disabled


def test_disabled_cache_is_always_miss():
    cache = ImageCache(budget_bytes=0)
    assert not cache.enabled
    for rid in ("a", "b", "a"):
        look = cache.acquire(1, rid)
        assert look.status is LookupStatus.MISS  # never IN_FLIGHT: each encodes
        v = vec(1)
        done = cache.complete(1, v)
        assert not done.stored and done.reason == "disabled"
        assert done.vectors is v and done.waiters == ()
    assert len(cache) == 0 and cache.bytes_used == 0
    assert not cache.is_in_flight(1) and cache.peek(1) is None
    assert cache.pin(1, "a") is False and cache.unpin(1, "a") is False
    assert cache.release("a") == [] and cache.fail(1) == ()
    assert cache.evict(1) is False and cache.clear() == 0
    s = cache.stats()
    assert (s.hits, s.misses, s.coalesced, s.inserts) == (0, 3, 0, 0)
    assert (s.rejected_too_large, s.rejected_pinned_full) == (0, 0)
    cache.check_invariants()


def test_disabled_cache_still_validates_vectors():
    cache = ImageCache(budget_bytes=0)
    with pytest.raises(ValueError):
        cache.complete(1, torch.zeros(ROWS, HIDDEN))


# --------------------------------------------------------------------- metrics


def test_counters_after_a_known_sequence():
    cache = cache_of(2)
    put(cache, 1, "a")  # miss, insert
    cache.acquire(1, "b")  # hit
    cache.acquire(2, "a")  # miss
    cache.acquire(2, "b")  # coalesced
    cache.complete(2, vec(2))  # insert
    cache.release("a")
    cache.release("b")
    put(cache, 3, "c")  # miss, insert, evicts 1
    cache.acquire(4, "d")  # miss
    cache.complete(4, vec(4, rows=3 * ROWS))  # too large
    s = cache.stats()
    assert isinstance(s, ImageCacheStats)
    assert s.as_dict() == {
        "hits": 1,
        "misses": 4,
        "coalesced": 1,
        "inserts": 3,
        "evictions": 1,
        "evicted_bytes": ENTRY,
        "rejected_too_large": 1,
        "rejected_pinned_full": 0,
        "budget_bytes": 2 * ENTRY,
        "bytes_used": 2 * ENTRY,
        "bytes_pinned": ENTRY,
        "entries": 2,
        "pinned_entries": 1,
        "in_flight": 0,
    }
    assert s.lookups == 6


def test_stats_fields_are_classified_and_numeric():
    """Every field is either a counter or a gauge, so the exporter can map all."""
    s = cache_of(1).stats()
    d = s.as_dict()
    assert set(ImageCacheStats.COUNTERS) | set(ImageCacheStats.GAUGES) == set(d)
    assert not set(ImageCacheStats.COUNTERS) & set(ImageCacheStats.GAUGES)
    assert all(type(v) is int for v in d.values())


def test_stats_snapshot_is_immutable_and_detached():
    cache = cache_of(2)
    s = cache.stats()
    put(cache, 1, "a")
    assert s.misses == 0 and s.entries == 0
    with pytest.raises(AttributeError):
        s.hits = 5  # type: ignore[misc]


# ------------------------------------------------------------------ randomized


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_random_stream_never_exceeds_budget_or_mixes_images(seed):
    """Plan isolation test 10, first clause, plus the content check on every hit.

    1,500 random operations over 12 images of mixed sizes and 6 live request
    slots. After each one: the invariants hold, the budget is respected, every
    pinned image is still resident, and every tensor handed out is the one that
    belongs to its key.
    """
    rng = random.Random(seed)
    sizes = {k: rng.choice([1, 2, 3, 5, 8]) for k in range(12)}
    cache = ImageCache(budget_bytes=14 * HIDDEN * 2)
    expected_pins: dict[str, set[int]] = {}
    own: dict[tuple[str, int], torch.Tensor] = {}  # tensors callers keep on refusal
    next_id = 0
    live: list[str] = []
    pending: set[int] = set()

    for _ in range(1500):
        op = rng.random()
        if op < 0.50 or not live:
            if not live or (len(live) < 6 and rng.random() < 0.4):
                live.append(f"r{next_id}")
                next_id += 1
            rid = rng.choice(live)
            key = rng.randrange(12)
            look = cache.acquire(key, rid)
            if look.hit:
                assert torch.equal(look.vectors, vec(key, sizes[key]))
                expected_pins.setdefault(rid, set()).add(key)
            elif look.must_encode:
                pending.add(key)
            else:
                assert key in pending
        elif op < 0.75 and pending:
            key = rng.choice(sorted(pending))
            pending.discard(key)
            if rng.random() < 0.1:
                cache.fail(key)
            else:
                done = cache.complete(key, vec(key, sizes[key]))
                assert torch.equal(done.vectors, vec(key, sizes[key]))
                for rid in done.waiters:
                    if done.stored:
                        expected_pins.setdefault(rid, set()).add(key)
                    else:
                        own[(rid, key)] = done.vectors
        elif op < 0.85 and expected_pins:
            rid = rng.choice(sorted(expected_pins))
            if expected_pins[rid]:
                key = rng.choice(sorted(expected_pins[rid]))
                assert cache.unpin(key, rid) is True
                assert cache.unpin(key, rid) is False
                expected_pins[rid].discard(key)
        else:
            rid = live.pop(rng.randrange(len(live)))
            for handoff in cache.release(rid):
                assert handoff.new_owner in live
                assert cache.is_in_flight(handoff.key)
            expected_pins.pop(rid, None)
            pending = {k for k in pending if cache.is_in_flight(k)}

        cache.check_invariants()
        assert cache.bytes_used <= cache.budget_bytes
        for rid, keys in expected_pins.items():
            for key in keys:
                assert rid in cache.pinned_by(key), "a pinned entry was evicted"
                assert torch.equal(cache.peek(key), vec(key, sizes[key]))

    s = cache.stats()
    assert s.hits > 0 and s.evictions > 0 and s.coalesced > 0
    for (_, key), tensor in own.items():
        assert torch.equal(tensor, vec(key, sizes[key]))
