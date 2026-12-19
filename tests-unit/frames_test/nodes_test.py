"""Frames Engine nodes (frames_nodes/): each one gives exactly what the way it replaces gave."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes  # noqa: E402
from comfy_extras.nodes_images import ImageCrop  # noqa: E402
from comfy_extras.nodes_mask import ImageCompositeMasked, InvertMask  # noqa: E402
from frames_nodes import gif  # noqa: E402
from frames_nodes.nodes_frames import FramesCrop, FramesLayerOnFrames, FramesSaveGIF  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "gif_js.json"


def fixture():
    """Frames and the GIF FramesUI's encoder (src/engine/animation.mjs) made from them, and its frame timing."""
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def frames_of(case):
    return [np.frombuffer(base64.b64decode(f), np.uint8).reshape(case["height"], case["width"], 3) for f in case["frames"]]


# GIF


@pytest.mark.parametrize("name", ["noise", "gradient", "still", "big", "edge", "flat"])
def test_gif_is_byte_for_byte_the_one_framesui_makes(name):
    # noise: every color; gradient: one frame, so 256 colors and no transparency; still: a moving square on a background
    # with a little noise, so most pixels stay transparent; big: enough codes to fill the LZW table and clear it; flat:
    # one color, a palette of one; edge: two colors exactly at the "nearly equal" limit, which must count as a change.
    case = fixture()["cases"][name]
    assert gif.encode_gif(frames_of(case), case["delays"], **case["opts"]) == base64.b64decode(case["gif"])


def test_gif_frame_timing_is_framesuis():
    for t in fixture()["timing"]:
        assert gif.gif_timing(t["count"], t["fps"]) == (t["picks"], t["delays"]), (t["count"], t["fps"])


def test_rounding_follows_javascript():
    # Math.round: halves go up, and the largest double below one half rounds down (floor(x + 0.5) gets this one wrong).
    assert [gif.js_round(x) for x in (0.5, 1.5, 2.5, 12.5, 0.49999999999999994, -0.5, 3.4999)] == [1, 2, 3, 13, 0, 0, 3]


def test_gif_refuses_no_frames_and_frames_of_different_sizes():
    with pytest.raises(ValueError):
        gif.encode_gif([], [])
    with pytest.raises(ValueError):
        gif.encode_gif([np.zeros((4, 4, 3), np.uint8), np.zeros((4, 5, 3), np.uint8)], [5, 5])


def test_lzw_decodes_back_to_the_indices():
    # A plain LZW decoder, so the encoder is checked against the format and not only against FramesUI's output.
    rng = np.random.default_rng(3)
    for indices in (np.zeros(0, np.uint8), np.full(9000, 7, np.uint8), rng.integers(0, 256, 30000).astype(np.uint8)):
        assert decode_lzw(gif.lzw(indices)) == indices.tolist()


LZW_CASES = {
    "empty": np.zeros(0, np.uint8),
    "one": np.array([200], np.uint8),
    "flat": np.full(9000, 7, np.uint8),
    "noise": np.random.default_rng(5).integers(0, 256, 70000).astype(np.uint8),
    "few": np.random.default_rng(6).integers(250, 256, 50000).astype(np.uint8),
}


@pytest.mark.parametrize("name", list(LZW_CASES))
def test_pillow_lzw_gives_the_same_codes(name, monkeypatch):
    # Pillow's C encoder is used for speed; it has to give the very bytes of the Python one (and of FramesUI's), without
    # falling back to it.
    indices = LZW_CASES[name]
    if not len(indices):
        return
    # A GIF side is at most 65535 pixels (past that Pillow refuses and the Python LZW is used).
    sizes = [(w, len(indices) // w) for w in (1, 7, 100, len(indices)) if len(indices) % w == 0 and max(w, len(indices) // w) <= 65535]
    want = gif.lzw(indices)

    def slow(_):
        raise AssertionError("fell back to the Python LZW")

    monkeypatch.setattr(gif, "lzw", slow)
    for width, height in sizes:
        assert gif.lzw_fast(indices, width, height) == want, (width, height)


def test_pillow_lzw_falls_back_to_python_when_pillow_fails_or_interlaces(monkeypatch):
    indices = LZW_CASES["noise"][:4096]
    want = gif.lzw(indices)

    def broken(*a, **k):
        raise OSError("no GIF writer")

    with monkeypatch.context() as m:
        m.setattr(gif.Image.Image, "save", broken)
        assert gif.lzw_fast(indices, 64, 64) == want
    with monkeypatch.context() as m:
        m.setattr(gif, "_image_data", lambda data: b"\x07\x00")
        assert gif.lzw_fast(indices, 64, 64) == want
    # An interlaced image has its rows in another order: not taken.
    real_save = gif.Image.Image.save
    with monkeypatch.context() as m:
        m.setattr(gif.Image.Image, "save", lambda self, fp, fmt, **k: real_save(self, fp, fmt, **{**k, "interlace": True}))
        assert gif.lzw_fast(indices, 64, 64) == want


def test_dither_in_float32_is_the_float64_sum():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (37, 23, 3)).astype(np.uint8)
    table = rng.integers(0, 255, 32768).astype(np.uint8)
    y, x = np.mgrid[0:37, 0:23]
    for dither in (12, 7, 3.5, 0):
        d = (gif.BAYER[((y & 3) << 2) | (x & 3)] / 16 - 0.5) * dither
        v = np.clip(frame.astype(np.float64) + d[..., None], 0, 255).astype(np.int64)
        want = table[((v[..., 0] >> 3) << 10) | ((v[..., 1] >> 3) << 5) | (v[..., 2] >> 3)].reshape(-1)
        assert np.array_equal(gif.index_frame(frame, table, dither), want), dither


def decode_lzw(data):
    assert data[0] == 8
    raw, i = bytearray(), 1
    while data[i]:
        raw += data[i + 1 : i + 1 + data[i]]
        i += 1 + data[i]
    assert i == len(data) - 1
    acc = bits = 0
    size, clear, eoi = 9, 256, 257
    table, prev, out, pos = None, None, [], 0
    while True:
        while bits < size:
            acc |= raw[pos] << bits
            pos += 1
            bits += 8
        code = acc & ((1 << size) - 1)
        acc >>= size
        bits -= size
        if code == clear:
            table, prev, size = [[k] for k in range(256)] + [None, None], None, 9
            continue
        if code == eoi:
            return out
        entry = table[code] if code < len(table) else table[prev] + table[prev][:1]
        out += entry
        if prev is not None:
            table.append(table[prev] + entry[:1])
            if len(table) == 1 << size and size < 12:
                size += 1
        prev = code


def test_save_gif_writes_the_framesui_gif_to_the_output_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("folder_paths.get_output_directory", lambda: str(tmp_path))
    case = fixture()["cases"]["still"]
    images = torch.from_numpy(np.stack(frames_of(case)).astype(np.float32) / 255.0)
    out = FramesSaveGIF.execute(images, "Frames_loop", 24.0)
    saved = out.ui.as_dict()
    assert saved["animated"] == (True,)
    [result] = saved["images"]
    assert (result["subfolder"], result["type"]) == ("", "output")
    picks, delays = gif.gif_timing(len(case["frames"]), 24.0)
    want = gif.encode_gif([np.clip(255.0 * images[i].numpy(), 0, 255).astype(np.uint8) for i in picks], delays)
    assert (tmp_path / result["filename"]).read_bytes() == want
    assert result["filename"].startswith("Frames_loop_") and result["filename"].endswith("_.gif")


def test_save_gif_timing_follows_the_clip_length_when_given(tmp_path, monkeypatch):
    # 48 frames in 4 seconds is 12 per second, whatever fps says.
    monkeypatch.setattr("folder_paths.get_output_directory", lambda: str(tmp_path))
    images = torch.rand(48, 8, 8, 3, generator=torch.Generator().manual_seed(1))
    a = FramesSaveGIF.execute(images, "a", 30.0, 4.0).ui.as_dict()["images"][0]["filename"]
    b = FramesSaveGIF.execute(images, "b", 12.0).ui.as_dict()["images"][0]["filename"]
    assert (tmp_path / a).read_bytes() == (tmp_path / b).read_bytes()
    c = FramesSaveGIF.execute(images, "c", 30.0).ui.as_dict()["images"][0]["filename"]
    assert (tmp_path / c).read_bytes() != (tmp_path / a).read_bytes()


# Crop


@pytest.mark.parametrize(
    "box",
    [(64, 32, 0, 0), (20, 10, 5, 7), (100, 100, 40, 20), (8, 8, 500, 3), (8, 8, 3, 500), (1, 1, 63, 31), (64, 32, 63, 31)],
)
def test_crop_is_upstream_image_crop(box):
    # Inside, past the right and bottom edges, a start beyond the image (moved to the last pixel), a batch of three.
    image = torch.rand(3, 32, 64, 3, generator=torch.Generator().manual_seed(2))
    width, height, x, y = box
    want = ImageCrop.execute(image, width, height, x, y).result[0]
    got = FramesCrop.execute(image, width, height, x, y).result[0]
    assert torch.equal(got, want)


# Layer on every frame


def upstream_layer(images, layer, mask):
    """FramesUI's way before this node: LoadImage -> InvertMask -> ImageCompositeMasked with resize_source."""
    alpha = None if mask is None else InvertMask.execute(mask).result[0]
    return ImageCompositeMasked.execute(images, layer, 0, 0, True, alpha).result[0]


@pytest.mark.parametrize(
    "frames,layers,masks,size",
    [(7, 1, 1, (40, 24)), (1, 1, 1, (40, 24)), (5, 1, None, (13, 9)), (6, 2, 1, (40, 24)), (5, 1, 2, (64, 32)), (3, 1, 1, (100, 70))],
)
def test_layer_on_every_frame_is_upstream_composite(frames, layers, masks, size, monkeypatch):
    # A layer smaller than the frames (stretched), the same size, larger, without a mask, and batches of layers or masks
    # smaller than the video (repeated from the start). Few frames per round, so the rounds are exercised too.
    monkeypatch.setattr(FramesLayerOnFrames, "CHUNK", 2)
    g = torch.Generator().manual_seed(4)
    images = torch.rand(frames, 32, 64, 3, generator=g)
    layer = torch.rand(layers, size[1], size[0], 3, generator=g)
    mask = None if masks is None else (torch.rand(masks, size[1], size[0], generator=g) > 0.5).float() * torch.rand(masks, size[1], size[0], generator=g)
    got = FramesLayerOnFrames.execute(images, layer, mask).result[0]
    assert torch.equal(got, upstream_layer(images, layer, mask))
    assert got.shape == images.shape


def test_layer_on_every_frame_does_not_change_its_input():
    images = torch.rand(4, 16, 16, 3)
    before = images.clone()
    FramesLayerOnFrames.execute(images, torch.rand(1, 8, 8, 3), torch.rand(1, 8, 8))
    assert torch.equal(images, before)


# Loading


@pytest.fixture
def restore_node_mappings():
    class_mappings = dict(nodes.NODE_CLASS_MAPPINGS)
    display_name_mappings = dict(nodes.NODE_DISPLAY_NAME_MAPPINGS)
    try:
        yield
    finally:
        nodes.NODE_CLASS_MAPPINGS.clear()
        nodes.NODE_CLASS_MAPPINGS.update(class_mappings)
        nodes.NODE_DISPLAY_NAME_MAPPINGS.clear()
        nodes.NODE_DISPLAY_NAME_MAPPINGS.update(display_name_mappings)


@pytest.mark.asyncio
async def test_the_engine_loads_the_frames_nodes(restore_node_mappings):
    for name in ("FramesCrop", "FramesLayerOnFrames", "FramesSaveGIF"):
        nodes.NODE_CLASS_MAPPINGS.pop(name, None)
    assert await nodes.init_frames_nodes() == []
    for name, display in (("FramesCrop", "Crop by Numbers"), ("FramesLayerOnFrames", "Layer on Every Frame"), ("FramesSaveGIF", "Save GIF")):
        node = nodes.NODE_CLASS_MAPPINGS[name]
        assert node.RELATIVE_PYTHON_MODULE == "frames_nodes.nodes_frames"
        assert nodes.NODE_DISPLAY_NAME_MAPPINGS[name] == display
        assert node.GET_SCHEMA().category == "Frames"


@pytest.mark.asyncio
async def test_init_extra_nodes_loads_them_with_the_builtin_ones(restore_node_mappings, monkeypatch):
    seen = []

    async def frames():
        seen.append("frames")
        return ["nodes_broken.py"]

    monkeypatch.setattr(nodes, "init_frames_nodes", frames)
    monkeypatch.setattr(nodes, "init_builtin_extra_nodes", lambda: _async([]))
    monkeypatch.setattr(nodes, "init_public_apis", lambda: _async(None))
    warnings = []
    monkeypatch.setattr(nodes.logging, "warning", lambda msg, *a: warnings.append(msg))
    await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
    assert seen == ["frames"]
    # A Frames node that fails to import is reported like a built-in one.
    assert any("IMPORT FAILED: nodes_broken.py" in w for w in warnings)


async def _async(value):
    return value
