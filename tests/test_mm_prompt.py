"""
Prompt builder for image requests.

The structural tests need nothing but this repository. Two more tests compare
against the real tokenizer and the real Hugging Face processor; they run when
`SMOLVLM_PROCESSOR_DIR` names a directory holding the model's `tokenizer.json`
and processor config files (no weights needed), and skip otherwise.

    SMOLVLM_PROCESSOR_DIR=/path/to/SmolVLM2-2.2B-Instruct pytest tests/test_mm_prompt.py
"""

import os
from pathlib import Path

import pytest

from serving.multimodal import prompt as P
from serving.multimodal import virtual_ids
from serving.multimodal.tiles import TileGrid, expansion_length, tile_grid

QUESTION_IDS = [7306, 346, 5125, 451, 2443, 47]     # "Can you describe this image?"
QUESTION = "Can you describe this image?"
HASH_A = 0x00112233445566778899AABBCCDDEEFF
HASH_B = HASH_A ^ 1

# (width, height, longest_edge): every grid shape the probe in hf_reference.py hits.
SIZES = [(384, 384), (512, 384), (640, 480), (640, 427), (640, 426), (500, 375),
         (480, 640), (427, 640), (1024, 768), (1536, 1536), (640, 320), (2000, 500),
         (500, 2000), (1920, 1080), (333, 500)]
EDGES = [384, 768, 1152, 1536]
CASES = [(w, h, e) for e in EDGES for (w, h) in SIZES]


def grid_of(rows, cols):
    return TileGrid(rows=rows, cols=cols, resized=(0, 0), snapped=(0, 0))


@pytest.mark.parametrize(("w", "h", "edge"), CASES)
def test_length_equals_expansion_length(w, h, edge):
    g = tile_grid(h, w, longest_edge=edge)
    ids = P.expand_image_ids(g)
    assert len(ids) == expansion_length(g)
    assert ids.count(P.IMAGE_TOKEN_ID) == g.image_tokens
    full = P.build_prompt_ids(QUESTION_IDS, g)
    assert len(full) == 3 + expansion_length(g) + len(QUESTION_IDS) + 5


def test_the_plans_example_is_1097_tokens():
    g = tile_grid(480, 640)
    assert len(P.build_prompt_ids(QUESTION_IDS, g)) == 1097


def test_row_col_ids():
    assert P.row_col_id(1, 1) == 49153
    assert P.row_col_id(1, 2) == 49154
    assert P.row_col_id(2, 1) == 49159
    assert P.row_col_id(4, 4) == 49174
    assert P.row_col_id(6, 6) == 49188
    for bad in [(0, 1), (1, 0), (7, 1), (1, 7)]:
        with pytest.raises(ValueError):
            P.row_col_id(*bad)


def test_unsplit_image_layout():
    ids = P.expand_image_ids(grid_of(0, 0))
    assert ids == [49189, 49152] + [49190] * 81 + [49189]


def test_two_by_two_layout_token_by_token():
    img = [49190] * 81
    want = (
        [49189, 49153] + img + [49189, 49154] + img + [198]
        + [49189, 49159] + img + [49189, 49160] + img + [1116]
        + [49189, 49152] + img + [49189]
    )
    assert P.expand_image_ids(grid_of(2, 2)) == want


def test_full_prompt_layout():
    g = grid_of(0, 0)
    ids = P.build_prompt_ids(QUESTION_IDS, g)
    assert ids[:3] == [1, 11126, 42]
    assert ids[3:3 + 84] == P.expand_image_ids(g)
    assert ids[87:93] == QUESTION_IDS
    assert ids[93:] == [49279, 198, 9519, 9531, 42]


@pytest.mark.parametrize(("rows", "cols"), [(0, 0), (1, 4), (3, 4), (4, 3), (4, 4), (2, 2)])
def test_virtual_form_matches_real_form(rows, cols):
    g = grid_of(rows, cols)
    real = P.build_prompt_ids(QUESTION_IDS, g)
    virt = P.build_prompt_virtual_ids(QUESTION_IDS, g, HASH_A)
    assert len(virt) == len(real)
    assert P.real_ids(virt) == real
    assert P.real_ids(real) == real
    assert P.image_position_count(virt) == P.image_position_count(real) == g.image_tokens
    # Virtual ids sit exactly where 49190 sat, and nowhere else.
    for r, v in zip(real, virt, strict=True):
        assert (v < 0) == (r == P.IMAGE_TOKEN_ID)
        if v >= 0:
            assert v == r


def test_virtual_indices_count_up_in_prompt_order():
    g = grid_of(3, 4)
    virt = [t for t in P.expand_image_virtual_ids(g, HASH_A) if t < 0]
    decoded = [virtual_ids.decode(t) for t in virt]
    assert [h for h, _ in decoded] == [HASH_A] * 1053
    assert [i for _, i in decoded] == list(range(1053))


def test_global_tile_gets_the_last_81_indices():
    g = grid_of(2, 2)
    ids = P.expand_image_virtual_ids(g, HASH_A)
    at = ids.index(P.GLOBAL_IMG_TOKEN_ID)
    tail = [virtual_ids.decode(t)[1] for t in ids[at + 1:at + 82]]
    assert tail == list(range(4 * 81, 5 * 81))


def test_two_images_share_no_image_positions():
    g = grid_of(3, 4)
    a = P.build_prompt_virtual_ids(QUESTION_IDS, g, HASH_A)
    b = P.build_prompt_virtual_ids(QUESTION_IDS, g, HASH_B)
    assert a != b
    assert not {t for t in a if t < 0} & {t for t in b if t < 0}
    # The shared prefix ends at the first image position: 3 prefix tokens plus
    # `<fake><row_1_col_1>`.
    first_diff = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    assert first_diff == 5
    # Same image twice: identical lists.
    assert a == P.build_prompt_virtual_ids(QUESTION_IDS, g, HASH_A)


def test_grid_larger_than_the_vocabulary_is_rejected():
    with pytest.raises(ValueError, match="6x6"):
        P.expand_image_ids(grid_of(7, 2))


def test_image_too_large_for_virtual_index_is_rejected():
    # 6 x 6 + 1 = 37 tiles = 2,997 positions: fine as real ids, too many for 11 bits.
    g = grid_of(6, 6)
    assert len(P.expand_image_ids(g)) == expansion_length(g)
    with pytest.raises(ValueError, match="virtual id"):
        P.expand_image_virtual_ids(g, HASH_A)


# --------------------------------------------------------------------------- #
# against the real tokenizer and processor (optional)
# --------------------------------------------------------------------------- #

PROC_DIR = os.environ.get("SMOLVLM_PROCESSOR_DIR")
needs_files = pytest.mark.skipif(
    not PROC_DIR or not (Path(PROC_DIR) / "tokenizer.json").exists(),
    reason="set SMOLVLM_PROCESSOR_DIR to a directory with the model's tokenizer.json "
           "and processor configs to compare against Hugging Face")


@needs_files
def test_ids_equal_the_tokenizers_for_the_processors_string():
    """Our id list == tokenizer(the string the HF processor builds), every grid shape."""
    tokenizers = pytest.importorskip("tokenizers")
    proc_mod = pytest.importorskip("transformers.models.smolvlm.processing_smolvlm")
    tok = tokenizers.Tokenizer.from_file(str(Path(PROC_DIR) / "tokenizer.json"))

    def enc(s):
        return tok.encode(s, add_special_tokens=True).ids

    before, placeholder, after = P.question_text_segments(QUESTION)
    assert placeholder == "<image>"
    assert enc(before) == list(P.USER_PREFIX_IDS)
    assert enc(QUESTION) == QUESTION_IDS
    assert enc(after) == QUESTION_IDS + list(P.ASSISTANT_SUFFIX_IDS)

    seen = set()
    for w, h, edge in CASES:
        g = tile_grid(h, w, longest_edge=edge)
        if (g.rows, g.cols) in seen:
            continue
        seen.add((g.rows, g.cols))
        text = before + proc_mod.get_image_prompt_string(
            g.rows, g.cols, 81, fake_token_around_image="<fake_token_around_image>",
            image_token="<image>", global_image_token="<global-img>") + after
        assert enc(text) == P.build_prompt_ids(QUESTION_IDS, g), (g.rows, g.cols)
    assert len(seen) >= 8


@needs_files
@pytest.mark.slow
def test_ids_equal_the_real_processors_input_ids():
    """End to end: real image processor + chat template + tokenizer, every probe size."""
    pytest.importorskip("torchvision")
    pytest.importorskip("num2words")
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    proc = transformers.AutoProcessor.from_pretrained(PROC_DIR)
    messages = [{"role": "user",
                 "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    assert text == "".join(P.question_text_segments(QUESTION))
    question_ids = proc.tokenizer(QUESTION, add_special_tokens=False)["input_ids"]

    for w, h, edge in CASES:
        img = Image.new("RGB", (w, h), (120, 90, 60))
        kw = {} if edge == 1536 else {"size": {"longest_edge": edge}}
        enc = proc(text=text, images=[img], return_tensors="pt", **kw)
        g = tile_grid(h, w, longest_edge=edge)
        assert enc["input_ids"][0].tolist() == P.build_prompt_ids(question_ids, g), (w, h, edge)
        assert enc["pixel_values"].shape[1] == g.n_tiles
