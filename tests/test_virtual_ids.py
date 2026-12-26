"""Virtual ids: negative integers that name (image hash, position index)."""

import random

import pytest

from serving.multimodal import virtual_ids as v

H_MAX = (1 << 128) - 1


@pytest.mark.parametrize("h", [0, 1, 0xDEADBEEF, 1 << 127, H_MAX])
@pytest.mark.parametrize("i", [0, 1, 80, 81, 1376, v.MAX_INDEX])
def test_round_trip(h, i):
    vid = v.encode(h, i)
    assert vid < 0
    assert v.is_virtual(vid)
    assert v.decode(vid) == (h, i)


def test_formula_is_the_plans():
    assert v.encode(5, 3) == -(1 + (5 << 11) + 3)
    assert v.encode(0, 0) == -1
    assert v.INDEX_BITS == 11
    assert v.MAX_INDEX == 2047


def test_real_token_ids_are_not_virtual():
    for tok in (0, 1, 198, 49190, 49279):
        assert not v.is_virtual(tok)
    with pytest.raises(ValueError, match="real token id"):
        v.decode(49190)


def test_ids_are_unique_across_hashes_and_indices():
    rng = random.Random(0)
    hashes = [rng.getrandbits(128) for _ in range(50)] + [0, 1, 2, H_MAX]
    seen = set()
    for h in hashes:
        for i in (0, 1, 2, 1376, 2047):
            seen.add(v.encode(h, i))
    assert len(seen) == len(set(hashes)) * 5


def test_neighbouring_hashes_do_not_overlap():
    # The last index of hash h and the first index of hash h + 1 are adjacent
    # integers, never the same one.
    assert v.encode(7, v.MAX_INDEX) - 1 == v.encode(8, 0)


def test_virtual_ids_list_matches_encode():
    h = 0x0123456789ABCDEF0123456789ABCDEF
    assert v.virtual_ids(h, 81) == [v.encode(h, i) for i in range(81)]
    assert v.virtual_ids(h, 81, start=162) == [v.encode(h, i) for i in range(162, 243)]
    assert v.virtual_ids(h, 0) == []


def test_ids_work_as_dictionary_keys_and_tuple_elements():
    # The radix cache keys on tuples of ids, so equality and hashing must work
    # for integers far beyond 64 bits.
    a = tuple(v.virtual_ids(H_MAX, 4))
    b = tuple(v.virtual_ids(H_MAX, 4))
    c = tuple(v.virtual_ids(H_MAX - 1, 4))
    assert a == b
    assert hash(a) == hash(b)
    assert a != c
    assert {a: 1}[b] == 1


@pytest.mark.parametrize(("h", "i"), [(-1, 0), (1 << 128, 0), (0, -1), (0, 2048)])
def test_encode_rejects_out_of_range(h, i):
    with pytest.raises(ValueError):
        v.encode(h, i)


def test_virtual_ids_rejects_too_many_positions():
    with pytest.raises(ValueError, match="at most 2048"):
        v.virtual_ids(1, 2049)
    with pytest.raises(ValueError):
        v.virtual_ids(1, 10, start=2040)
    assert len(v.virtual_ids(1, 2048)) == 2048


def test_decode_rejects_a_value_too_large_for_128_bits():
    with pytest.raises(ValueError, match="out of range"):
        v.decode(-(1 + ((1 << 128) << 11)))
