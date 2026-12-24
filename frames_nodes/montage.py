"""Film editing for FramesUI: measure the shots, then draw and mix the edited film from a list of cuts.

FramesUI decides the edit (src/engine/montage.mjs) and sends it as numbers; nothing here guesses. The same edit and the same
files give the same pixels and the same sound: every random thing (speed lines, noise) comes from the edit's seed.

Frames are drawn and encoded one at a time (two shots at most stay in memory), so a film never fills the RAM.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterator

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RATE = 48000
FLASHES = ("ink", "invert", "white", "black")
EFFECTS = ("whoosh", "hit", "charge", "tail", "glint", "low", "wind", "room")
MAX_FRAMES = 60 * 60 * 5


# Reading


def without_dropouts(frames: list[np.ndarray]) -> list[np.ndarray]:
    """One or two all-black frames between bright ones become the frame before them.

    Wan 2.2 sometimes draws them in the middle of fast anime action (its latent decodes the same way in every precision):
    in the film they read as a glitch, and they count as a flash nobody asked for. A real cut to black is longer."""
    dark = [float(f[::8, ::8].mean()) < 5 for f in frames]
    out, i = list(frames), 0
    while i < len(out):
        if not dark[i]:
            i += 1
            continue
        end = i
        while end < len(out) and dark[end]:
            end += 1
        if i and end < len(out) and end - i <= 2 and min(float(out[i - 1][::8, ::8].mean()), float(out[end][::8, ::8].mean())) > 15:
            out[i:end] = [out[i - 1]] * (end - i)
        i = end
    return out


def read_frames(path: str) -> tuple[list[np.ndarray], float]:
    """Every frame (uint8 HxWx3) and the frame rate."""
    with av.open(path) as c:
        if not c.streams.video:
            raise ValueError("No video in this file")
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
        rate = float(s.average_rate or s.guessed_rate or 24)
    if not frames:
        raise ValueError("No frames in this video")
    return without_dropouts(frames), rate


def read_sound(path: str) -> np.ndarray | None:
    """The sound as float32 (samples, 2) at 48 kHz, starting at time zero; None without a sound track."""
    with av.open(path) as c:
        if not c.streams.audio:
            return None
        s = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        parts: list[np.ndarray] = []
        first = None
        for f in c.decode(s):
            if first is None:
                first = float(f.time or 0)
            parts += [r.to_ndarray() for r in resampler.resample(f)]
        parts += [r.to_ndarray() for r in resampler.resample(None)]
    if not parts:
        return None
    sound = np.concatenate(parts, axis=1).T.astype(np.float32)
    lead = round((first or 0) * RATE)
    if lead > 0:
        sound = np.concatenate([np.zeros((lead, 2), np.float32), sound])
    return sound[-lead:] if lead < 0 else sound


# Measuring


def motion_of(frames: list[np.ndarray]) -> tuple[list[float], list[list[float]]]:
    """How much each frame changed from the one before (0 to 1) and where (0 to 1, from the top left).

    A camera move changes everything a little; what stands out from the frame's own median change is the action."""
    h, w = frames[0].shape[:2]
    size = (96, max(16, round(96 * h / w)))
    small = [np.asarray(Image.fromarray(f).convert("L").resize(size, Image.BILINEAR), dtype=np.float32) / 255 for f in frames]
    moved, where = [0.0], [[0.5, 0.5]]
    ys, xs = np.mgrid[0 : size[1], 0 : size[0]]
    for a, b in zip(small, small[1:]):
        d = np.abs(b - a)
        d = np.clip(d - np.median(d), 0, None)
        moved.append(round(float(d.mean()), 5))
        p = d * d
        total = float(p.sum())
        if total > 1e-6:
            where.append([round(float((xs * p).sum() / total / (size[0] - 1)), 3), round(float((ys * p).sum() / total / (size[1] - 1)), 3)])
        else:
            where.append([0.5, 0.5])
    return moved, where


def loudness(sound: np.ndarray, step: int = RATE // 50) -> list[float]:
    """The volume (RMS) of every 20 ms, both channels counted: mixed to mono first, opposite channels cancel and sound reads as silence."""
    n = len(sound) // step
    power = (sound[: n * step] ** 2).mean(axis=1).reshape(n, step).mean(axis=1)
    return [round(float(v), 5) for v in np.sqrt(power)]


def facts(path: str) -> dict[str, Any]:
    """What the edit is planned with."""
    frames, rate = read_frames(path)
    sound = read_sound(path)
    moved, where = motion_of(frames)
    return {
        "fps": round(rate, 4),
        "frames": len(frames),
        "width": frames[0].shape[1],
        "height": frames[0].shape[0],
        "motion": moved,
        "focus": where,
        "sound": loudness(sound) if sound is not None else None,
    }


# The edit


@dataclass
class Step:
    """A run of frames of the film taken from one shot. Times in seconds of the shot, everything else in parts of 1."""

    src: int
    start: float
    end: float
    n: int
    hold: int = 1
    zoom: tuple[float, float] = (1.0, 1.0)
    at: tuple[float, float] = (0.5, 0.5)
    shake: tuple[float, float] = (0.0, 0.0)
    flash: str | None = None
    lines: float = 0.0
    grade: float = 0.0
    fade: str | None = None


@dataclass
class Edit:
    fps: float
    width: int
    height: int
    steps: list[Step]
    seed: int = 0
    captions: list[dict[str, Any]] = field(default_factory=list)
    sounds: list[dict[str, Any]] = field(default_factory=list)
    effects: list[dict[str, Any]] = field(default_factory=list)
    music: dict[str, Any] | None = None

    @property
    def frames(self) -> int:
        return sum(s.n for s in self.steps)


def _num(v: Any, low: float, high: float, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a number")
    if not low <= v <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return float(v)


def _pair(v: Any, default: float, low: float, high: float, name: str) -> tuple[float, float]:
    if v is None:
        return (default, default)
    if not isinstance(v, list) or len(v) != 2:
        raise ValueError(f"{name} must have two numbers")
    return (_num(v[0], low, high, name), _num(v[1], low, high, name))


def read_edit(raw: Any, shots: int, layers: int = 0) -> Edit:
    """Checks every field: a wrong edit stops here, with the reason, and not in the middle of the film."""
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list) or not raw["steps"]:
        raise ValueError("The edit needs steps")

    def each(name: str) -> list[tuple[str, dict[str, Any]]]:
        given = [] if raw.get(name) is None else raw[name]
        if not isinstance(given, list) or not all(isinstance(x, dict) for x in given):
            raise ValueError(f"{name} must be a list of objects")
        return [(f"{name}[{i}]", x) for i, x in enumerate(given)]

    steps = []
    for at, s in each("steps"):
        flash, fade = s.get("flash"), s.get("fade")
        if flash is not None and flash not in FLASHES:
            raise ValueError(f"{at}.flash is unknown")
        if fade not in (None, "in", "out"):
            raise ValueError(f"{at}.fade is unknown")
        steps.append(
            Step(
                src=int(_num(s.get("src"), 0, shots - 1, f"{at}.src")),
                start=_num(s.get("from"), 0, 3600, f"{at}.from"),
                end=_num(s.get("to"), 0, 3600, f"{at}.to"),
                n=int(_num(s.get("n"), 1, MAX_FRAMES, f"{at}.n")),
                hold=int(_num(s.get("hold", 1), 1, 12, f"{at}.hold")),
                zoom=_pair(s.get("zoom"), 1, 1, 3, f"{at}.zoom"),
                at=_pair(s.get("at"), 0.5, 0, 1, f"{at}.at"),
                shake=_pair(s.get("shake"), 0, -0.2, 0.2, f"{at}.shake"),
                flash=flash,
                lines=_num(s.get("lines", 0), 0, 1, f"{at}.lines"),
                grade=_num(s.get("grade", 0), 0, 1, f"{at}.grade"),
                fade=fade,
            )
        )
    width, height = int(_num(raw.get("width"), 16, 8192, "width")), int(_num(raw.get("height"), 16, 8192, "height"))
    if width % 2 or height % 2:
        raise ValueError("width and height must be even")
    edit = Edit(fps=_num(raw.get("fps"), 1, 120, "fps"), width=width, height=height, steps=steps, seed=int(_num(raw.get("seed", 0), 0, 2**32 - 1, "seed")))
    if edit.frames > MAX_FRAMES:
        raise ValueError("The film is too long")
    for at, c in each("captions"):
        edit.captions.append({"layer": int(_num(c.get("layer"), 0, layers - 1, f"{at}.layer")), "from": int(_num(c.get("from"), 0, edit.frames, f"{at}.from")), "to": int(_num(c.get("to"), 0, edit.frames, f"{at}.to"))})
    for at, c in each("sounds"):
        sound: dict[str, Any] = {"src": int(_num(c.get("src"), 0, shots - 1, f"{at}.src"))}
        for k, default, top in (("at", None, 3600), ("from", None, 3600), ("seconds", None, 3600), ("gain", 1, 4), ("in", 0.02, 10), ("out", 0.02, 10)):
            sound[k] = _num(c.get(k, default), 0, top, f"{at}.{k}")
        edit.sounds.append(sound)
    for at, c in each("effects"):
        if c.get("kind") not in EFFECTS:
            raise ValueError(f"{at}.kind is unknown")
        edit.effects.append({"kind": c["kind"], "at": _num(c.get("at"), 0, 3600, f"{at}.at"), "seconds": _num(c.get("seconds", 1), 0.02, 600, f"{at}.seconds"), "gain": _num(c.get("gain", 1), 0, 4, f"{at}.gain")})
    m = raw.get("music")
    if m is not None:
        if not isinstance(m, dict):
            raise ValueError("music must be an object")
        edit.music = {"start": _num(m.get("start", 0), 0, 36000, "music.start"), "gain": _num(m.get("gain", 1), 0, 4, "music.gain"), "under": _num(m.get("under", 1), 0, 1, "music.under")}
    return edit


# Drawing


def otsu(gray: np.ndarray) -> int:
    """The level that best splits a picture into dark and light."""
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m / w0 - (m[-1] - m) / w1) ** 2
    between[~np.isfinite(between)] = -1
    return int(np.argmax(between))


def ink(frame: np.ndarray, turned: bool) -> np.ndarray:
    """An impact frame: only black and white, as if drawn with a brush."""
    gray = np.asarray(Image.fromarray(frame).convert("L").filter(ImageFilter.GaussianBlur(max(1.0, frame.shape[1] / 500))))
    light = gray > otsu(gray)
    return np.repeat(np.where(light != turned, 255, 0).astype(np.uint8)[..., None], 3, axis=2)


def graded(frame: np.ndarray, amount: float) -> np.ndarray:
    """Deeper blacks, a little more color and a glow around what shines."""
    h, w = frame.shape[:2]
    v = frame.astype(np.float32) / 255
    curve = v * v * (3 - 2 * v)
    v = v + (np.clip((curve - 0.02) / 0.98, 0, 1) - v) * (0.55 * amount)
    gray = (v @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    v = np.clip(gray + (v - gray) * (1 + 0.15 * amount), 0, 1)
    shine = np.clip((v.max(axis=2, keepdims=True) - 0.72) / 0.28, 0, 1) * v
    small = Image.fromarray((shine * 255).astype(np.uint8)).resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
    glow = np.asarray(small.filter(ImageFilter.GaussianBlur(w / 90)).resize((w, h), Image.BILINEAR), np.float32) / 255
    v = 1 - (1 - v) * (1 - glow * 0.45 * amount)
    return (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)


def speed_lines(size: tuple[int, int], at: tuple[float, float], strength: float, seed: int) -> Image.Image:
    """Lines that run from the edges to the point of the action, as a mask (white where there is a line)."""
    w, h = size
    rng = np.random.default_rng(seed)
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = at[0] * w, at[1] * h
    far = math.hypot(max(cx, w - cx), max(cy, h - cy)) * 1.1
    for _ in range(round(70 + 90 * strength)):
        a = rng.uniform(0, 2 * math.pi)
        inner = far * rng.uniform(0.42, 0.8) * (1.15 - 0.25 * strength)
        half = rng.uniform(0.0015, 0.009)
        tip = (cx + math.cos(a) * inner, cy + math.sin(a) * inner)
        left = (cx + math.cos(a - half) * far, cy + math.sin(a - half) * far)
        right = (cx + math.cos(a + half) * far, cy + math.sin(a + half) * far)
        draw.polygon([tip, left, right], fill=round(255 * rng.uniform(0.45, 0.95) * min(1, 0.4 + strength)))
    return mask.filter(ImageFilter.GaussianBlur(0.7))


def framed(frame: np.ndarray, size: tuple[int, int], zoom: float, at: tuple[float, float], dx: float, dy: float) -> tuple[np.ndarray, tuple[float, float]]:
    """The frame at the film's size (cut to its shape, closer by zoom around a point, moved by dx and dy) and where the point is now.

    The window never leaves the picture: near an edge the move gets smaller instead of showing black."""
    h, w = frame.shape[:2]
    W, H = size
    if (w, h) == (W, H) and zoom == 1 and not dx and not dy:
        return frame, at
    scale = min(w / W, h / H) / zoom
    vw, vh = W * scale, H * scale
    # Zoom 1 shows the center; closer, the chosen point goes to the middle.
    pull = min(1.0, (zoom - 1) * 5)
    x = min(max(0.0, w * (0.5 + (at[0] - 0.5) * pull) + dx * vw - vw / 2), w - vw)
    y = min(max(0.0, h * (0.5 + (at[1] - 0.5) * pull) + dy * vh - vh / 2), h - vh)
    out = np.asarray(Image.fromarray(frame).resize((W, H), Image.LANCZOS if scale > 1 else Image.BICUBIC, box=(x, y, x + vw, y + vh)))
    return out, (min(1.0, max(0.0, (at[0] * w - x) / vw)), min(1.0, max(0.0, (at[1] * h - y) / vh)))


def draw_step(step: Step, frames: list[np.ndarray], rate: float, edit: Edit, first: int) -> Iterator[np.ndarray]:
    size = (edit.width, edit.height)
    last_pick, base = -1, frames[0]
    for k in range(step.n):
        # hold: the drawing changes every 2 or 3 frames, as in anime; the camera (zoom, shake, lines) moves in every frame.
        t = step.start + (step.end - step.start) * ((k - k % step.hold) / step.n)
        pick = min(len(frames) - 1, max(0, int(t * rate + 1e-6)))
        if pick != last_pick:
            base = graded(frames[pick], step.grade) if step.grade else frames[pick]
            last_pick = pick
        p = k / max(1, step.n - 1)
        zoom = step.zoom[0] + (step.zoom[1] - step.zoom[0]) * p * p * (3 - 2 * p)
        dx = dy = 0.0
        if step.shake != (0.0, 0.0):
            # A blow: the first push goes with it, then it swings back and dies out.
            swing = math.cos(k * 2.2) * math.exp(-4 * p)
            dx, dy = step.shake[0] * swing, step.shake[1] * swing
            zoom = max(zoom, 1 + 2 * max(abs(step.shake[0]), abs(step.shake[1])))
        out, point = framed(base, size, zoom, step.at, dx, dy)
        turned = step.flash == "invert"
        if step.flash in ("ink", "invert"):
            out = ink(out, turned)
        elif step.flash:
            out = np.full((edit.height, edit.width, 3), 255 if step.flash == "white" else 0, np.uint8)
        if step.lines and step.flash not in ("white", "black"):
            mask = np.asarray(speed_lines(size, point, step.lines, (edit.seed * 1000003 + (first + k) // 2) % 2**32), np.float32)[..., None] / 255
            out = (out * (1 - mask) + (0 if step.flash == "ink" else 255) * mask + 0.5).astype(np.uint8)
        if step.fade:
            keep = (k + 1) / step.n if step.fade == "in" else 1 - (k + 1) / step.n
            out = (out.astype(np.float32) * keep + 0.5).astype(np.uint8)
        yield out


def layer_on(frame: np.ndarray, layer: np.ndarray, seen: float) -> np.ndarray:
    """A see-through picture (uint8 RGBA, the film's size) over the frame."""
    rows = np.nonzero(layer[..., 3].any(axis=1))[0]
    if not len(rows):
        return frame
    a, b = rows[0], rows[-1] + 1
    out = frame.copy()
    alpha = layer[a:b, :, 3:].astype(np.float32) / 255 * seen
    out[a:b] = (out[a:b] * (1 - alpha) + layer[a:b, :, :3] * alpha + 0.5).astype(np.uint8)
    return out


def film_frames(edit: Edit, read: Callable[[int], tuple[list[np.ndarray], float]], layers: list[np.ndarray]) -> Iterator[np.ndarray]:
    """The frames of the film, in order. read gives a shot's frames and rate; the last two shots read stay in memory."""
    kept: OrderedDict[int, tuple[list[np.ndarray], float]] = OrderedDict()
    now = 0
    for step in edit.steps:
        if step.src not in kept:
            while len(kept) > 1:
                kept.popitem(last=False)
            kept[step.src] = read(step.src)
        kept.move_to_end(step.src)
        for frame in draw_step(step, *kept[step.src], edit, now):
            for c in edit.captions:
                if c["from"] <= now < c["to"]:
                    frame = layer_on(frame, layers[c["layer"]], min(1.0, (now - c["from"] + 1) / 3))
            yield frame
            now += 1


# Sound


def _band(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Only what lies between two frequencies, with soft edges."""
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    keep = 1 / (1 + (hz / high) ** 6)
    if low > 0:
        keep = keep * (1 - 1 / (1 + (hz / low) ** 6))
    out = np.fft.irfft(np.fft.rfft(x) * keep, len(x))
    return out / max(1e-9, float(np.abs(out).max()))


def effect(kind: str, seconds: float, seed: int) -> np.ndarray:
    """A sound made here from sines and noise (float32 mono, peak 1): nothing recorded, so nothing to license."""
    n = max(2, round(seconds * RATE))
    t = np.arange(n) / RATE
    p = t / seconds
    noise = np.random.default_rng(seed).standard_normal(n)
    wave = lambda hz: np.sin(2 * np.pi * np.cumsum(hz) / RATE)  # noqa: E731
    if kind == "whoosh":
        x = (_band(noise, 300, 1400) * (1 - p) + _band(noise, 900, 5000) * p) * np.sin(np.pi * p**1.8) ** 2
    elif kind == "hit":
        x = wave(46 + 100 * np.exp(-26 * t)) * np.exp(-7 * t) + 0.7 * _band(noise, 200, 3500) * np.exp(-38 * t) + 0.4 * _band(noise, 2500, 9000) * np.exp(-90 * t)
    elif kind == "charge":
        hz = 70 + 260 * p**2.2
        x = (0.5 * wave(hz) + 0.25 * wave(2.01 * hz) + 0.5 * _band(noise, 400, 3000) * p) * p**1.6
    elif kind == "tail":
        x = (0.7 * np.sin(2 * np.pi * 41 * t) + 0.6 * _band(noise, 25, 150)) * np.exp(-3.2 * p)
    elif kind == "glint":
        x = sum(np.sin(2 * np.pi * hz * t) * np.exp(-r * t) for hz, r in ((3136, 9), (4699, 12), (6272, 16)))
    elif kind == "low":
        x = wave(34 + 30 * np.exp(-4 * t)) * np.exp(-2.6 * p) + 0.25 * _band(noise, 30, 220) * np.exp(-5 * p)
    elif kind == "wind":
        x = _band(noise, 90, 700) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * t + seed % 7) * np.sin(2 * np.pi * 0.11 * t + 1))
    else:  # room
        x = _band(noise, 40, 320)
    edge = min(n // 2, round((0.4 if kind in ("wind", "room") else 0.004) * RATE))
    if kind not in ("hit", "glint", "low"):
        x[:edge] *= np.linspace(0, 1, edge)
    x[n - edge :] *= np.linspace(1, 0, edge)
    peak = float(np.abs(x).max())
    return (x / peak if peak > 0 else x).astype(np.float32)


def _put(track: np.ndarray, x: np.ndarray, at: int) -> None:
    end = min(len(track), at + len(x))
    if at < end:
        track[at:end] += x[: end - at]


def _duck(voices: np.ndarray, under: float, length: int) -> np.ndarray:
    """The music's volume through the film: under while someone speaks (and 0.3 s before), back slowly afterwards."""
    step = RATE // 50
    level = np.sqrt((voices[: len(voices) // step * step].reshape(-1, step, 2) ** 2).mean(axis=(1, 2)))
    talk = level > max(0.004, 0.12 * float(level.max()) if len(level) else 0)
    gain, g = np.ones(len(talk) + 1, np.float32), under if talk[:15].any() else 1.0
    for i in range(len(talk)):
        near = bool(talk[i : i + 15].any())
        g += ((under if near else 1.0) - g) * (0.22 if near else 0.045)
        gain[i] = g
    gain[-1] = g
    return np.interp(np.arange(length) / step, np.arange(len(gain)), gain).astype(np.float32)


def film_sound(edit: Edit, read: Callable[[int], np.ndarray | None], music: np.ndarray | None) -> np.ndarray | None:
    """The mix (float32, samples x 2), as long as the film; None when nothing sounds."""
    total = round(edit.frames / edit.fps * RATE)
    voices = np.zeros((total, 2), np.float32)
    heard = False
    kept: dict[int, np.ndarray | None] = {}
    for s in edit.sounds:
        if s["src"] not in kept:
            kept[s["src"]] = read(s["src"])
        whole = kept[s["src"]]
        a = round(s["from"] * RATE)
        x = np.zeros((0, 2), np.float32) if whole is None else whole[a : a + round(s["seconds"] * RATE)] * np.float32(s["gain"])
        if not len(x):
            continue
        up, down = min(len(x), round(s["in"] * RATE)), min(len(x), round(s["out"] * RATE))
        if up:
            x[:up] *= np.linspace(0, 1, up, dtype=np.float32)[:, None]
        if down:
            x[len(x) - down :] *= np.linspace(1, 0, down, dtype=np.float32)[:, None]
        _put(voices, x, round(s["at"] * RATE))
        heard = True
    mix = voices.copy()
    if music is not None and edit.music:
        a = round(edit.music["start"] * RATE)
        m = music[a : a + total] * np.float32(edit.music["gain"])
        if len(m):
            if edit.music["under"] < 1 and heard:
                m = m * _duck(voices, edit.music["under"], len(m))[:, None]
            fade = min(len(m), round(0.6 * RATE))
            m[len(m) - fade :] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
            _put(mix, m, 0)
            heard = True
    for i, e in enumerate(edit.effects):
        _put(mix, np.repeat((effect(e["kind"], e["seconds"], edit.seed + i) * np.float32(e["gain"]))[:, None], 2, axis=1), round(e["at"] * RATE))
        heard = True
    if not heard:
        return None
    # A soft ceiling: up to 0.7 nothing changes, above it the peaks bend instead of clipping.
    size = np.abs(mix)
    return np.where(size <= 0.7, mix, np.sign(mix) * (0.7 + 0.27 * np.tanh((size - 0.7) / 0.27))).astype(np.float32)


# Writing


def write_film(path: str, edit: Edit, frames: Iterator[np.ndarray], sound: np.ndarray | None, tick: Callable[[int], None] = lambda n: None) -> int:
    """H.264 (yuv420p, plays anywhere) and AAC. Returns how many frames went in."""
    count = 0
    rate = Fraction(edit.fps).limit_denominator(1001)
    with av.open(path, "w", format="mp4", options={"movflags": "+faststart"}) as out:
        v = out.add_stream("libx264", rate=rate)
        v.width, v.height, v.pix_fmt = edit.width, edit.height, "yuv420p"
        v.options = {"crf": "17", "preset": "medium"}
        c = v.codec_context
        c.color_range, c.colorspace, c.color_primaries, c.color_trc = 1, 1, 1, 1
        a = out.add_stream("aac", rate=RATE, layout="stereo") if sound is not None else None
        if a is not None:
            a.bit_rate = 192000
        for frame in frames:
            f = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24").reformat(format="yuv420p", dst_colorspace="ITU709", dst_color_range="MPEG")
            f.pts, f.time_base = count, 1 / rate
            out.mux(v.encode(f))
            count += 1
            tick(count)
        out.mux(v.encode(None))
        if a is not None:
            for i in range(0, len(sound), 1024):
                f = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[i : i + 1024].T), format="fltp", layout="stereo")
                f.sample_rate, f.pts, f.time_base = RATE, i, Fraction(1, RATE)
                out.mux(a.encode(f))
            out.mux(a.encode(None))
    return count
