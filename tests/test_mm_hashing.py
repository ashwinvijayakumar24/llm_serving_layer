"""Image content hash: what makes two uploads share, or not share, a cache key."""

import hashlib

import pytest

from serving.multimodal import virtual_ids
from serving.multimodal.hashing import DOMAIN_TAG, HASH_BITS, hash_hex, image_hash
from serving.multimodal.preprocess import ProcessorSettings

MODEL = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
REV = "be92141c"
FP = ProcessorSettings().fingerprint()
DATA = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


def h(data=DATA, model=MODEL, rev=REV, fp=FP):
    return image_hash(data, model_id=model, revision=rev, processor_fingerprint=fp)


def test_deterministic_and_in_range():
    assert h() == h()
    assert 0 <= h() < 1 << 128
    assert HASH_BITS == 128
    assert len(hash_hex(h())) == 32
    assert int(hash_hex(h()), 16) == h()


def test_is_truncated_sha256_over_length_prefixed_fields():
    def field(b):
        return len(b).to_bytes(8, "big") + b

    digest = hashlib.sha256(
        field(DOMAIN_TAG) + field(MODEL.encode()) + field(REV.encode())
        + field(FP.encode()) + field(DATA)).digest()
    assert h() == int.from_bytes(digest[:16], "big")


def test_one_changed_byte_changes_the_hash():
    for pos in (0, len(DATA) // 2, len(DATA) - 1):
        other = bytearray(DATA)
        other[pos] ^= 1
        assert h(bytes(other)) != h()


def test_every_field_is_part_of_the_key():
    base = h()
    assert h(model="HuggingFaceTB/SmolVLM2-500M-Video-Instruct") != base
    assert h(rev="0000000") != base
    assert h(fp=ProcessorSettings(longest_edge=768).fingerprint()) != base
    assert h(data=DATA + b"\x00") != base


def test_field_boundaries_are_not_ambiguous():
    # Without length prefixes these two would feed SHA-256 the same bytes.
    assert h(model="ab", rev="c") != h(model="a", rev="bc")
    assert h(rev="x", fp="y" + FP) != h(rev="xy", fp=FP)
    assert h(data=b"", fp="abc") != h(data=b"c", fp="ab")


def test_accepts_bytes_like_and_rejects_text():
    assert h(bytearray(DATA)) == h()
    assert h(memoryview(DATA)) == h()
    with pytest.raises(TypeError):
        h("not bytes")


def test_fingerprint_separates_every_setting():
    base = ProcessorSettings()
    variants = [
        ProcessorSettings(longest_edge=768),
        ProcessorSettings(tile=364),
        ProcessorSettings(do_image_splitting=False),
        ProcessorSettings(resample=3),
        ProcessorSettings(image_mean=(0.48, 0.45, 0.4)),
        ProcessorSettings(image_std=(0.26, 0.26, 0.27)),
        ProcessorSettings(rescale_factor=1.0),
    ]
    prints = {s.fingerprint() for s in variants} | {base.fingerprint()}
    assert len(prints) == len(variants) + 1
    assert ProcessorSettings().fingerprint() == base.fingerprint()
    assert base.with_overrides(longest_edge=768) == ProcessorSettings(longest_edge=768)
    assert base.with_overrides() is base
    with pytest.raises(ValueError):
        base.with_overrides(longest_edge=0)


def test_hash_fits_a_virtual_id():
    vid = virtual_ids.encode(h(), 1376)
    assert virtual_ids.decode(vid) == (h(), 1376)


def test_same_bytes_under_two_settings_give_disjoint_virtual_ids():
    a = h()
    b = h(fp=ProcessorSettings(longest_edge=768).fingerprint())
    assert not set(virtual_ids.virtual_ids(a, 1053)) & set(virtual_ids.virtual_ids(b, 1053))
