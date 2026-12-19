"""Animated GIF encoder, a port of FramesUI's (src/engine/animation.mjs) that gives the same bytes.

One palette for the whole clip (median cut over a 15-bit histogram), so colors do not flicker from frame to frame; 4x4
ordered dithering, which does not crawl between frames the way error diffusion does; pixels that barely changed are
left transparent (palette entry 255), so what stays still compresses into long runs; LZW with a minimum code size of 8, by Pillow's C encoder, which gives the same codes as the
JavaScript one (lzw below is the same algorithm in Python, kept for when Pillow does not give a plain block).

Every rounding and tie-break follows the JavaScript one (Math.round, the first minimum, a stable sort), because FramesUI
compares this encoder's output with its own byte for byte.
"""

from __future__ import annotations

import io
import math
from typing import Sequence

import numpy as np
from PIL import Image

# Above this a GIF gets heavy and the motion hardly changes: extra frames are skipped.
GIF_MAX_FPS = 15
BAYER = np.array([0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5], dtype=np.float64)


def js_round(x: float) -> int:
    """Math.round: halves go up. floor(x + 0.5) would round 0.49999999999999994 up."""
    r = math.floor(x)
    return r + 1 if x - r >= 0.5 else r


def gif_timing(count: int, fps: float) -> tuple[list[int], list[int]]:
    """Which frames go into the GIF and how long each stays (hundredths of a second, the GIF unit).

    Each delay is rounded on the running total, so the whole GIF lasts as long as the video."""
    step = max(1, math.ceil(fps / GIF_MAX_FPS))
    picks = list(range(0, count, step))

    def at(i: int) -> int:
        return js_round((i * 100) / fps)

    delays = [max(2, at(picks[n + 1] if n + 1 < len(picks) else count) - at(i)) for n, i in enumerate(picks)]
    return picks, delays


def _keys(rgb: np.ndarray) -> np.ndarray:
    """15-bit color keys of uint8 RGB values (any shape ending in 3)."""
    c = rgb.astype(np.int64)
    return ((c[..., 0] >> 3) << 10) | ((c[..., 1] >> 3) << 5) | (c[..., 2] >> 3)


def _part(keys: np.ndarray, c: int) -> np.ndarray:
    return (keys >> (10 - 5 * c)) & 31


def palette(frames: Sequence[np.ndarray], max_colors: int = 256) -> tuple[np.ndarray, int]:
    """Palette of up to max_colors for all frames (uint8 HxWx3): median cut on the 15-bit histogram.

    Returns 256x3 uint8 colors (unused entries are black) and how many are used."""
    hist = np.zeros(32768, dtype=np.int64)
    # About 4 million points are looked at: the rest does not change the palette.
    total = sum(f.shape[0] * f.shape[1] for f in frames)
    step = max(1, total // 4_000_000)
    for f in frames:
        hist += np.bincount(_keys(f.reshape(-1, 3)[::step]), minlength=32768)

    def box_of(keys: np.ndarray) -> dict:
        span = [int(p.max() - p.min()) for p in (_part(keys, c) for c in range(3))]
        axis = span.index(max(span))
        return {"keys": keys, "count": int(hist[keys].sum()), "axis": axis, "size": span[axis]}

    boxes = [box_of(np.nonzero(hist)[0])]
    while len(boxes) < max_colors:
        # The box with most points times the widest side: cut where it is most wrong.
        best = -1
        for i, box in enumerate(boxes):
            if box["size"] > 0 and (best < 0 or box["count"] * box["size"] > boxes[best]["count"] * boxes[best]["size"]):
                best = i
        if best < 0:
            break
        box = boxes[best]
        keys = box["keys"][np.argsort(_part(box["keys"], box["axis"]), kind="stable")]
        # The first cut (from 1 to len - 2) where the points before it reach half; len - 1 when none does.
        seen = np.cumsum(hist[keys][: max(0, len(keys) - 2)]) * 2 >= box["count"]
        cut = int(np.argmax(seen)) + 1 if seen.any() else len(keys) - 1
        boxes[best : best + 1] = [box_of(keys[:cut]), box_of(keys[cut:])]

    colors = np.zeros((256, 3), dtype=np.uint8)
    for i, box in enumerate(boxes):
        keys = box["keys"]
        weights = hist[keys]
        for c in range(3):
            total_c = int(((_part(keys, c) * 8 + 4) * weights).sum())
            colors[i, c] = js_round(total_c / max(1, box["count"]))
    return colors, max(1, len(boxes))


def nearest(colors: np.ndarray, count: int) -> np.ndarray:
    """The nearest palette entry for each of the 32768 15-bit colors (weighted squares; the first one wins a tie)."""
    k = np.arange(32768)
    rgb = np.stack([((k >> 10) & 31) * 8 + 4, ((k >> 5) & 31) * 8 + 4, (k & 31) * 8 + 4], axis=1)
    d = rgb[:, None, :] - colors[None, :count, :].astype(np.int64)
    dist = d[..., 0] ** 2 * 2 + d[..., 1] ** 2 * 4 + d[..., 2] ** 2 * 3
    return np.argmin(dist, axis=1).astype(np.uint8)


_DITHER: dict[tuple[int, int, float], np.ndarray] = {}


def _dither(height: int, width: int, dither: float) -> np.ndarray:
    """The ordered dithering offset of each pixel (HxWx1, float64), computed once per size."""
    key = (height, width, dither)
    if key not in _DITHER:
        y, x = np.mgrid[0:height, 0:width]
        _DITHER.clear()
        _DITHER[key] = ((BAYER[((y & 3) << 2) | (x & 3)] / 16 - 0.5) * dither)[..., None]
    return _DITHER[key]


def index_frame(frame: np.ndarray, table: np.ndarray, dither: float = 12) -> np.ndarray:
    """Palette indices of one frame (uint8 HxWx3), with ordered dithering (dither 0 turns it off)."""
    h, w = frame.shape[:2]
    # Each offset is (BAYER - 8) * dither / 16: with a whole dither, a multiple of 1/16, which float32 holds exactly, so the
    # sums are the same as JavaScript's doubles (and half the memory). Any other dither stays in float64.
    exact = float(dither).is_integer()
    v = frame.astype(np.float32 if exact else np.float64)
    if dither:
        v += _dither(h, w, dither).astype(v.dtype)
    # The JavaScript shift truncates the float; after the clamp every value is 0 or more, so truncating is flooring.
    np.clip(v, 0, 255, out=v)
    c = v.astype(np.int32)
    return table[((c[..., 0] >> 3) << 10) | ((c[..., 1] >> 3) << 5) | (c[..., 2] >> 3)].reshape(-1)


def lzw(indices: np.ndarray) -> bytes:
    """GIF LZW (minimum code size 8, up to 12 bits), already in sub-blocks of up to 255 bytes.

    The loop only finds the codes and their sizes; packing them into bits happens once, with numpy (most of the time went
    to packing byte by byte)."""
    MIN = 8
    CLEAR = 1 << MIN
    EOI = CLEAR + 1
    size = MIN + 1
    codes: dict[int, int] = {}
    get = codes.get
    nxt = EOI + 1
    sent = [CLEAR]
    sizes = [size]
    data = indices.tobytes()
    if data:
        prefix = data[0]
        for k in data[1:]:
            key = (prefix << 8) | k
            code = get(key)
            if code is not None:
                prefix = code
                continue
            sent.append(prefix)
            sizes.append(size)
            if nxt == 4096:
                sent.append(CLEAR)
                sizes.append(size)
                codes.clear()
                nxt = EOI + 1
                size = MIN + 1
            else:
                if nxt >= 1 << size:
                    size += 1
                codes[key] = nxt
                nxt += 1
            prefix = k
        sent.append(prefix)
        sizes.append(size)
    sent.append(EOI)
    sizes.append(size)
    # Codes are packed from the lowest bit up; a code shifted to its place spans at most three bytes, and codes never share
    # a bit, so adding the bytes up is the same as joining their bits.
    width = np.array(sizes, dtype=np.int64)
    at = np.concatenate(([0], np.cumsum(width)[:-1]))
    value = np.array(sent, dtype=np.int64) << (at & 7)
    first = at >> 3
    length = (int(width.sum()) + 7) // 8
    packed = np.zeros(length + 3, dtype=np.int64)
    for i in range(3):
        packed += np.bincount(first + i, weights=(value >> (8 * i)) & 255, minlength=length + 3).astype(np.int64)
    out = packed[:length].astype(np.uint8).tobytes()
    blocks = bytearray([MIN])
    for i in range(0, len(out), 255):
        piece = out[i : i + 255]
        blocks.append(len(piece))
        blocks += piece
    blocks.append(0)
    return bytes(blocks)


def _image_data(data: bytes) -> bytes | None:
    """The LZW data of the first image in a GIF: the minimum code size byte through the 0 that ends the sub-blocks."""
    i = 13
    if data[10] & 0x80:
        i += 3 * (2 << (data[10] & 7))
    while i < len(data) and data[i] == 0x21:
        i += 2
        while data[i]:
            i += 1 + data[i]
        i += 1
    if i >= len(data) or data[i] != 0x2C or data[i + 9] & 0x40:  # an image, not interlaced
        return None
    flags = data[i + 9]
    i += 10
    if flags & 0x80:
        i += 3 * (2 << (flags & 7))
    start = i
    i += 1
    while data[i]:
        i += 1 + data[i]
    return data[start : i + 1]


def lzw_fast(indices: np.ndarray, width: int, height: int) -> bytes:
    """lzw, by Pillow's C encoder (about 15 times faster): the image is saved as a one-image GIF and its data taken out.

    optimize=False keeps the indices as they are and interlace=False keeps the rows in order (both are on by default).
    Anything else than a plain block with a minimum code size of 8 goes to lzw."""
    try:
        im = Image.frombuffer("P", (width, height), np.ascontiguousarray(indices, dtype=np.uint8).tobytes(), "raw", "P", 0, 1)
        im.putpalette(bytes(768))
        buf = io.BytesIO()
        im.save(buf, "GIF", optimize=False, interlace=False)
        block = _image_data(buf.getvalue())
    except Exception:
        block = None
    return block if block and block[0] == 8 else lzw(indices)


def _le(n: int) -> bytes:
    return bytes([n & 255, (n >> 8) & 255])


def encode_gif(frames: Sequence[np.ndarray], delays: Sequence[int], dither: float = 12, near: int = 400) -> bytes:
    """Animated GIF that loops forever. frames: uint8 HxWx3, all the same size; delays in hundredths of a second.

    near: the difference (squared, weighted per channel) below which a pixel stays as it was; 0 accepts only equal."""
    if not len(frames):
        raise ValueError("No frames")
    height, width = frames[0].shape[:2]
    if any(f.shape[:2] != (height, width) for f in frames):
        raise ValueError("Frames of different sizes")
    # Entry 255 means "the same as the frame before" (transparent) once there is more than one frame.
    colors, count = palette(frames, 255 if len(frames) > 1 else 256)
    table = nearest(colors, count)
    c = colors.astype(np.int64)
    parts = [
        b"GIF89a" + _le(width) + _le(height) + bytes([0xF7, 0, 0]),
        colors.tobytes(),
        # NETSCAPE2.0: loop forever.
        bytes([0x21, 0xFF, 11]) + b"NETSCAPE2.0" + bytes([3, 1, 0, 0, 0]),
    ]
    shown = None
    for i, f in enumerate(frames):
        now = index_frame(f, table, dither)
        if shown is None:
            shown = now.copy()
            sent = now
        else:
            # Nearly equal also counts as equal: below one palette step the difference cannot be seen, and a generated
            # video changes a little in every pixel each frame. The comparison is with what is on screen (shown), so the
            # error does not add up.
            a, b = c[now], c[shown]
            d = 2 * (a[:, 0] - b[:, 0]) ** 2 + 4 * (a[:, 1] - b[:, 1]) ** 2 + 3 * (a[:, 2] - b[:, 2]) ** 2
            same = (now == shown) | (d < near)
            sent = np.where(same, 255, now).astype(np.uint8)
            shown[~same] = now[~same]
        # Frame control: stays on screen (disposal 1) for its delay, entry 255 transparent from the second frame on;
        # descriptor without a local palette.
        delay = delays[i] if i < len(delays) else 10
        parts.append(bytes([0x21, 0xF9, 4, 0x05 if i else 0x04]) + _le(delay) + bytes([255, 0, 0x2C, 0, 0, 0, 0]) + _le(width) + _le(height) + bytes([0]))
        parts.append(lzw_fast(sent, width, height))
    parts.append(b"\x3b")
    return b"".join(parts)
