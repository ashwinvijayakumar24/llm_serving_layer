"""
The image-processor wrapper.

The wrapper's own logic (overrides, the tile-grid check, the result shape) is
tested with a stand-in image processor, so it runs anywhere torch is installed.
One more test runs the real Hugging Face image processor when
`SMOLVLM_PROCESSOR_DIR` is set and torchvision is installed.
"""

import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from serving.multimodal.preprocess import (
    ProcessorSettings,
    decode_image,
    preprocess_bytes,
    preprocess_image,
)
from serving.multimodal.tiles import tile_grid


class FakeImageProcessor:
    """Returns what the real one would for shape purposes, and records its arguments."""

    size = {"longest_edge": 1536}
    max_image_size = {"longest_edge": 384}
    do_image_splitting = True
    resample = SimpleNamespace(value=1)
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    rescale_factor = 1 / 255

    def __init__(self, lie_about_grid=False, pad=False):
        self.calls = []
        self.lie_about_grid = lie_about_grid
        self.pad = pad

    def __call__(self, images, size, do_image_splitting, return_row_col_info, return_tensors):
        self.calls.append({"size": size, "do_image_splitting": do_image_splitting,
                           "return_row_col_info": return_row_col_info,
                           "return_tensors": return_tensors})
        w, h = images[0][0].size
        g = tile_grid(h, w, longest_edge=size["longest_edge"],
                      do_image_splitting=do_image_splitting)
        rows = g.rows + (1 if self.lie_about_grid else 0)
        mask = torch.ones(1, g.n_tiles, 384, 384)
        if self.pad:
            mask[0, 0, -1, -1] = 0
        return {"pixel_values": torch.zeros(1, g.n_tiles, 3, 384, 384, dtype=torch.float64),
                "pixel_attention_mask": mask, "rows": [[rows]], "cols": [[g.cols]]}


def image(w, h):
    return SimpleNamespace(size=(w, h))


def test_defaults_are_read_from_the_processor():
    s = ProcessorSettings.from_image_processor(FakeImageProcessor())
    assert s == ProcessorSettings()
    assert s.longest_edge == 1536
    assert s.tile == 384
    assert s.resample == 1


def test_default_call():
    ip = FakeImageProcessor()
    out = preprocess_image(ip, image(640, 480))
    assert out.pixel_values.shape == (13, 3, 384, 384)
    assert out.pixel_values.dtype == torch.float32
    assert (out.grid.rows, out.grid.cols, out.n_tiles) == (3, 4, 13)
    assert (out.width, out.height) == (640, 480)
    assert out.settings == ProcessorSettings()
    assert ip.calls == [{"size": {"longest_edge": 1536}, "do_image_splitting": True,
                         "return_row_col_info": True, "return_tensors": "pt"}]


@pytest.mark.parametrize(("edge", "tiles"), [(384, 1), (768, 5), (1152, 10), (1536, 13)])
def test_longest_edge_override_reaches_the_processor(edge, tiles):
    ip = FakeImageProcessor()
    out = preprocess_image(ip, image(640, 480), longest_edge=edge)
    assert ip.calls[0]["size"] == {"longest_edge": edge}
    assert out.n_tiles == tiles
    assert out.settings.longest_edge == edge
    assert out.settings.fingerprint() != ProcessorSettings().fingerprint() or edge == 1536


def test_splitting_can_be_turned_off():
    ip = FakeImageProcessor()
    out = preprocess_image(ip, image(640, 480), do_image_splitting=False)
    assert ip.calls[0]["do_image_splitting"] is False
    assert (out.n_tiles, out.grid.split) == (1, False)
    assert out.settings.do_image_splitting is False


def test_a_grid_disagreement_is_an_error():
    with pytest.raises(RuntimeError, match="tile grid mismatch"):
        preprocess_image(FakeImageProcessor(lie_about_grid=True), image(640, 480))


def test_padding_inside_a_tile_is_an_error():
    with pytest.raises(RuntimeError, match="padding"):
        preprocess_image(FakeImageProcessor(pad=True), image(640, 480))


def test_decode_and_preprocess_bytes():
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("L", (64, 48), 200).save(buf, format="PNG")
    img = decode_image(buf.getvalue())
    assert (img.mode, img.size) == ("RGB", (64, 48))
    out = preprocess_bytes(FakeImageProcessor(), buf.getvalue())
    assert (out.width, out.height, out.n_tiles) == (64, 48, 13)
    with pytest.raises(ValueError, match="could not decode"):
        decode_image(b"this is not an image")


PROC_DIR = os.environ.get("SMOLVLM_PROCESSOR_DIR")


@pytest.mark.slow
@pytest.mark.skipif(
    not PROC_DIR or not (Path(PROC_DIR) / "preprocessor_config.json").exists(),
    reason="set SMOLVLM_PROCESSOR_DIR to a directory with the model's preprocessor_config.json")
def test_real_image_processor():
    pytest.importorskip("torchvision")
    Image = pytest.importorskip("PIL.Image")
    from serving.multimodal.preprocess import load_image_processor

    ip = load_image_processor(PROC_DIR)
    assert ProcessorSettings.from_image_processor(ip) == ProcessorSettings()
    for (w, h), edge, tiles in [((640, 480), None, 13), ((480, 640), None, 13),
                                ((384, 384), None, 17), ((2000, 500), None, 5),
                                ((640, 480), 768, 5), ((640, 480), 384, 1)]:
        img = Image.new("RGB", (w, h), (120, 90, 60))
        out = preprocess_image(ip, img, longest_edge=edge)
        assert out.pixel_values.shape == (tiles, 3, 384, 384), (w, h, edge)
        assert out.pixel_values.dtype == torch.float32
        # (120, 90, 60) / 255, then (x - 0.5) / 0.5. A flat image stays flat.
        want = torch.tensor([120, 90, 60]) / 255 * 2 - 1
        assert torch.allclose(out.pixel_values.mean(dim=(0, 2, 3)), want, atol=2e-2)
    out = preprocess_image(ip, Image.new("RGB", (640, 480)), do_image_splitting=False)
    assert out.n_tiles == 1
