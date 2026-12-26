"""
Different images never share state: the key-level half of the isolation tests
(docs/private/VLM_SERVING_PLAN.md section 5, tests 1 to 6 and 9).

No model runs here. These tests build real SmolVLM2 prompts with the real
prompt builder and tile arithmetic, publish one into a real `RadixCache`, and
ask how much of another it would reuse. "Shared" below always means "the prefix
cache would hand this request that many blocks of the other request's KV".

Block size is 16, the server's default. A 640 x 480 photo's prompt is
`<|im_start|> User :` (3 ids), then 1,083 positions of image expansion that
start `<fake> <row_1_col_1>` (2 ids) before the first image position. So the
first image position is prompt position 5, inside block 0.
"""

from __future__ import annotations

import pytest
import torch

from serving.cache.radix import RadixCache
from serving.engine_iface import batch as B
from serving.memory.allocator import BlockAllocator
from serving.memory.block_table import SequenceBlocks
from serving.multimodal import prompt as P
from serving.multimodal import virtual_ids as vids
from serving.multimodal.hashing import image_hash
from serving.multimodal.preprocess import ProcessorSettings
from serving.multimodal.tiles import tile_grid

BLOCK = 16
QUESTION = [7306, 346, 5125, 451, 2443, 47]
MODEL = dict(model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct", revision="be92141c")
PHOTO_A = b"\xff\xd8\xff\xe0" + bytes(range(256)) * 40          # stand-ins for two files
PHOTO_B = b"\xff\xd8\xff\xe0" + bytes(reversed(range(256))) * 40
GRID = tile_grid(480, 640)                                       # 3 x 4 tiles + global


def key_of(data: bytes, longest_edge: int = 1536) -> int:
    fp = ProcessorSettings(longest_edge=longest_edge).fingerprint()
    return image_hash(data, processor_fingerprint=fp, **MODEL)


def prompt_for(data: bytes, question=QUESTION, longest_edge: int = 1536) -> list[int]:
    grid = tile_grid(480, 640, longest_edge=longest_edge)
    return P.build_prompt_virtual_ids(question, grid, key_of(data, longest_edge))


def cache_holding(*prompts: list[int]) -> RadixCache:
    """A prefix cache in which every given prompt's whole blocks are published."""
    alloc = BlockAllocator(num_blocks=4096, block_size=BLOCK)
    cache = RadixCache(alloc)
    for i, ids in enumerate(prompts):
        seq = SequenceBlocks(alloc, seq_id=i)
        seq.append(len(ids))
        cache.insert(ids, seq.block_ids)
    return cache


def image_blocks(ids: list[int]) -> set[int]:
    """Indices of the blocks that hold at least one image position."""
    return {pos // BLOCK for pos, t in enumerate(ids) if vids.is_virtual(t)}


def first_image_pos(ids: list[int]) -> int:
    return next(pos for pos, t in enumerate(ids) if vids.is_virtual(t))


def test_assembly_constants_match_the_virtual_id_module():
    assert B._VID_INDEX_BITS == vids.INDEX_BITS
    assert B._VID_INDEX_MASK == vids.MAX_INDEX
    for h, i in [(0, 0), (1, 5), ((1 << 128) - 1, vids.MAX_INDEX)]:
        value = -vids.encode(h, i) - 1
        assert (value >> B._VID_INDEX_BITS, value & B._VID_INDEX_MASK) == (h, i)


# -- test 1 -------------------------------------------------------------------


def test_two_images_of_the_same_size_have_disjoint_ids_and_share_nothing_past_the_image():
    a, b = prompt_for(PHOTO_A), prompt_for(PHOTO_B)
    assert len(a) == len(b) == 1097
    va = {t for t in a if vids.is_virtual(t)}
    vb = {t for t in b if vids.is_virtual(t)}
    assert len(va) == len(vb) == GRID.image_tokens == 1053
    assert not va & vb, "two different images produced a common virtual id"
    # Same shape, same question: every NON-image position is identical, so with
    # plain placeholder ids these two prompts would be one cache entry.
    assert P.real_ids(a) == P.real_ids(b)

    match = cache_holding(a).match(b)
    # The match stops at the block that holds the first image position. That is
    # block 0 here (position 5), so nothing at all is reused.
    assert match.n_tokens == (first_image_pos(b) // BLOCK) * BLOCK == 0
    assert not match.block_ids


# -- test 2 -------------------------------------------------------------------


def test_the_same_image_twice_gives_identical_ids_and_a_full_match():
    a, again = prompt_for(PHOTO_A), prompt_for(bytes(PHOTO_A))
    assert a == again
    match = cache_holding(a).match(again)
    # Everything but the last block: a request must compute at least one token.
    assert match.n_tokens == ((len(a) - 1) // BLOCK) * BLOCK == 1088
    assert image_blocks(a) <= set(range(match.depth + 1))


def test_the_same_image_with_a_new_question_reuses_the_whole_image():
    a = prompt_for(PHOTO_A)
    b = prompt_for(PHOTO_A, question=[900, 901, 902, 903])
    match = cache_holding(a).match(b)
    last_image = max(pos for pos, t in enumerate(b) if vids.is_virtual(t))
    assert match.n_tokens == ((last_image + 2) // BLOCK) * BLOCK    # + the closing <fake>
    assert match.n_tokens >= 1072


# -- test 3 -------------------------------------------------------------------


def test_the_same_bytes_under_another_longest_edge_get_other_ids():
    assert key_of(PHOTO_A, 1536) != key_of(PHOTO_A, 768)
    full, small = prompt_for(PHOTO_A), prompt_for(PHOTO_A, longest_edge=768)
    assert not {t for t in full if t < 0} & {t for t in small if t < 0}
    assert not cache_holding(full).match(small).block_ids


# -- test 4 -------------------------------------------------------------------


def test_one_changed_byte_shares_no_image_block():
    changed = bytearray(PHOTO_A)
    changed[len(changed) // 2] ^= 0x01
    a, b = prompt_for(PHOTO_A), prompt_for(bytes(changed))
    assert not {t for t in a if t < 0} & {t for t in b if t < 0}
    match = cache_holding(a).match(b)
    assert not set(range(match.depth)) & image_blocks(b)


# -- test 5 -------------------------------------------------------------------


def test_shared_text_before_an_image_is_reused_up_to_the_last_whole_block_only():
    system = list(range(1000, 1200))                 # 200 shared text ids in front
    a = system + prompt_for(PHOTO_A)
    b = system + prompt_for(PHOTO_B)
    first = first_image_pos(b)
    assert first == 205                              # inside block 12 (192..207)
    match = cache_holding(a).match(b)
    # Blocks 0..11 are pure shared text. Block 12 straddles text and image: its
    # 13 text ids agree and its 3 image positions do not, so it is NOT shared.
    assert match.n_tokens == 192 == (first // BLOCK) * BLOCK
    assert match.truncated_partial_block and match.truncated_tokens == first - 192
    assert not set(range(match.depth)) & image_blocks(b)


# -- test 6 -------------------------------------------------------------------


def test_the_same_image_at_another_position_shares_no_image_block():
    a = prompt_for(PHOTO_A)
    shifted = [1000, 1001, 1002] + a                 # identical but 3 positions later
    match = cache_holding(a).match(shifted)
    assert not match.block_ids
    # Block-aligned shift: every image block has the same CONTENT as before,
    # but a block is only reusable under the same preceding blocks.
    aligned = list(range(2000, 2000 + BLOCK)) + a
    assert not set(range(cache_holding(a).match(aligned).depth)) & image_blocks(aligned)


# -- test 9: a virtual id with no vectors never reaches a forward pass ---------


def _seq(ids, sources=None):
    alloc = BlockAllocator(num_blocks=64, block_size=BLOCK)
    blocks = SequenceBlocks(alloc, seq_id=0)
    blocks.append(len(ids))
    return B.ScheduledSeq(blocks=blocks, new_token_ids=list(ids), embed_sources=sources)


def test_text_path_refuses_a_virtual_id():
    with pytest.raises(ValueError, match="virtual id"):
        B.build_token_tensor([_seq([5, vids.encode(7, 0), 6])], "cpu")


def test_image_path_refuses_an_unknown_image_and_an_index_past_the_end():
    vec = torch.zeros(4, 8)
    with pytest.raises(ValueError, match="no image vectors"):
        B.build_token_inputs([_seq([5, vids.encode(7, 0)])], "cpu", 63)
    with pytest.raises(ValueError, match="no vectors for image"):
        B.build_token_inputs([_seq([5, vids.encode(7, 0)], {8: vec})], "cpu", 63)
    with pytest.raises(ValueError, match="has only 4"):
        B.build_token_inputs([_seq([vids.encode(7, 4)], {7: vec})], "cpu", 63)
    with pytest.raises(ValueError, match="no image placeholder"):
        B.build_token_inputs([_seq([vids.encode(7, 0)], {7: vec})], "cpu", None)


def test_spans_cover_exactly_the_image_rows_of_a_mixed_batch():
    va = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    vb = -torch.arange(40, dtype=torch.float32).reshape(10, 4)
    s0 = _seq([3, 4])                                              # text sequence
    # A chunk that starts in the middle of image 7 (vector 6), crosses a marker,
    # and then holds the first two vectors of image 9.
    s1 = _seq([*vids.virtual_ids(7, 4, 6), 50, *vids.virtual_ids(9, 2)], {7: va, 9: vb})
    tokens, spans = B.build_token_inputs([s0, s1], "cpu", 63)
    assert tokens.tolist() == [3, 4, 63, 63, 63, 63, 50, 63, 63]
    assert [(s.row, s.length, s.start) for s in spans] == [(2, 4, 6), (7, 2, 0)]
    rows, values = B.build_embed_override(spans, "cpu")
    assert rows.tolist() == [2, 3, 4, 5, 7, 8]
    assert torch.equal(values, torch.cat([va[6:10], vb[0:2]]))
