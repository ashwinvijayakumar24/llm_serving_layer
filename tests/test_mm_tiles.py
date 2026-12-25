"""Tile geometry: the table in docs/vlm/FINDINGS.md, as assertions."""

import pytest

from serving.multimodal.tiles import expansion_length, tile_grid

# (width, height) -> (rows, cols, image tokens, expansion length) at the defaults.
DEFAULTS = [
    ((384, 384), (4, 4, 1377, 1416)),
    ((1536, 1536), (4, 4, 1377, 1416)),
    ((512, 384), (3, 4, 1053, 1083)),
    ((640, 480), (3, 4, 1053, 1083)),
    ((640, 427), (3, 4, 1053, 1083)),
    ((1024, 768), (3, 4, 1053, 1083)),
    ((480, 640), (4, 3, 1053, 1084)),
    ((2000, 500), (1, 4, 405, 417)),
]


@pytest.mark.parametrize(("size", "want"), DEFAULTS)
def test_default_grid(size, want):
    w, h = size
    g = tile_grid(h, w)
    assert (g.rows, g.cols, g.image_tokens, expansion_length(g)) == want


def test_cost_depends_on_aspect_ratio_not_resolution():
    assert tile_grid(480, 640).image_tokens == tile_grid(1536, 2048).image_tokens


@pytest.mark.parametrize(("edge", "tokens"), [(384, 81), (768, 405), (1152, 810), (1536, 1053)])
def test_longest_edge_ladder_for_a_4_3_photo(edge, tokens):
    assert tile_grid(480, 640, longest_edge=edge).image_tokens == tokens


def test_unsplit_image_is_one_tile():
    g = tile_grid(480, 640, longest_edge=384)
    assert (g.rows, g.cols, g.n_tiles, expansion_length(g)) == (0, 0, 1, 84)
    g = tile_grid(480, 640, do_image_splitting=False)
    assert (g.n_tiles, g.image_tokens) == (1, 81)


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="positive"):
        tile_grid(0, 10)
