"""Film editing nodes (frames_nodes/montage.py): real videos in, a real film out."""

import json
import math
import os
from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from PIL import Image

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths  # noqa: E402
import nodes  # noqa: E402, F401
from frames_nodes import montage  # noqa: E402
from frames_nodes.nodes_frames import FramesEditFilm, FramesMeasureShots  # noqa: E402

W, H = 96, 160


def video(path, seconds=2.0, fps=24, size=(W, H), jump=None, tone=None, color=(40, 90, 160)):
    """A shot: a flat background, a bar that crosses the picture at the frame `jump`, a tone between two times."""
    n = round(seconds * fps)
    frames = []
    for i in range(n):
        f = np.full((size[1], size[0], 3), color, np.uint8)
        f[: size[1] // 8, :, :] = 250  # a light band on top: which way is up, and something for the ink frame
        if jump is not None and i >= jump:
            f[size[1] // 2 : size[1] // 2 + 30, size[0] // 2 :, :] = 235
        frames.append(f)
    with av.open(str(path), "w", format="mp4") as out:
        v = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        v.width, v.height, v.pix_fmt = size[0], size[1], "yuv420p"
        v.options = {"crf": "8"}
        a = out.add_stream("aac", rate=48000, layout="stereo") if tone else None
        for f in frames:
            out.mux(v.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        out.mux(v.encode(None))
        if a:
            t = np.arange(round(seconds * 48000)) / 48000
            x = (np.sin(2 * np.pi * 440 * t) * 0.4 * ((t >= tone[0]) & (t < tone[1]))).astype(np.float32)
            for i in range(0, len(x), 1024):
                s = av.AudioFrame.from_ndarray(np.stack([x[i : i + 1024]] * 2), format="fltp", layout="stereo")
                s.sample_rate, s.pts, s.time_base = 48000, i, Fraction(1, 48000)
                out.mux(a.encode(s))
            out.mux(a.encode(None))
    return str(path)


def edit_of(steps, **more):
    return montage.read_edit({"fps": 24, "width": W, "height": H, "seed": 1, "steps": steps, **more}, 4, 4)


def drawn(edit, clips, layers=()):
    return list(montage.film_frames(edit, lambda i: montage.read_frames(clips[i]), list(layers)))


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """The engine's output, input and temp folders, in a place of the test."""
    for name in ("output", "input", "temp"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(folder_paths, f"{name}_directory", str(tmp_path / name))
    return tmp_path


# Measuring


def test_measures_find_when_and_where_it_moves_and_what_sounds(tmp_path):
    f = montage.facts(video(tmp_path / "a.mp4", jump=30, tone=(0.5, 1.2)))
    assert (f["fps"], f["frames"], f["width"], f["height"]) == (24, 48, W, H)
    assert len(f["motion"]) == len(f["focus"]) == 48
    assert int(np.argmax(f["motion"])) == 30
    x, y = f["focus"][30]
    assert 0.6 < x < 0.9 and 0.5 < y < 0.75
    loud = [i * 0.02 for i, v in enumerate(f["sound"]) if v > 0.05]
    assert abs(loud[0] - 0.5) < 0.06 and abs(loud[-1] - 1.2) < 0.08
    json.dumps(f)


def test_a_silent_still_shot_measures_as_nothing(tmp_path):
    f = montage.facts(video(tmp_path / "a.mp4"))
    assert f["sound"] is None and max(f["motion"]) < 0.002


# Drawing


def test_a_lone_black_frame_becomes_the_one_before_it():
    lit = [np.full((16, 16, 3), 60 + i, np.uint8) for i in range(12)]
    black = np.zeros((16, 16, 3), np.uint8)

    def tone(frames):
        return [int(f[0, 0, 0]) for f in montage.without_dropouts(frames)]

    assert tone(lit[:4] + [black] + lit[5:]) == [60, 61, 62, 63, 63, *range(65, 72)]
    assert tone(lit[:4] + [black, black] + lit[6:])[3:7] == [63, 63, 63, 66]
    # A cut to black, a fade in, a fade out and a dark scene are meant: they stay.
    assert tone(lit[:4] + [black] * 3 + lit[7:])[4:7] == [0, 0, 0]
    assert tone([black] + lit[1:])[0] == 0
    assert tone(lit[:11] + [black])[-1] == 0
    night = np.full((16, 16, 3), 10, np.uint8)
    assert tone([night, black, night]) == [10, 0, 10]
    assert montage.without_dropouts([]) == []


def test_a_plain_edit_is_the_shot_itself(tmp_path):
    clip = video(tmp_path / "a.mp4", jump=10)
    source, _ = montage.read_frames(clip)
    out = drawn(edit_of([{"src": 0, "from": 0, "to": 2, "n": 48}]), [clip])
    assert len(out) == 48 and all(np.array_equal(a, b) for a, b in zip(out, source))


def test_hold_repeats_the_drawing_and_starts_where_it_should(tmp_path):
    clip = video(tmp_path / "a.mp4", jump=20)
    source, _ = montage.read_frames(clip)
    out = drawn(edit_of([{"src": 0, "from": 0.5, "to": 1.0, "n": 12, "hold": 3}]), [clip])
    for k, f in enumerate(out):
        assert np.array_equal(f, source[12 + k - k % 3]), k


def test_impact_frames_have_only_ink_and_paper_and_turn_over(tmp_path):
    clip = video(tmp_path / "a.mp4", jump=0)
    ink, turned = drawn(edit_of([{"src": 0, "from": 1, "to": 1, "n": 1, "flash": k} for k in ("ink", "invert")]), [clip])
    assert set(np.unique(ink)) == {0, 255} == set(np.unique(turned))
    assert np.array_equal(ink, 255 - turned)
    white, black = drawn(edit_of([{"src": 0, "from": 1, "to": 1, "n": 1, "flash": k} for k in ("white", "black")]), [clip])
    assert white.min() == 255 and black.max() == 0


def test_shake_and_zoom_never_show_an_edge(tmp_path):
    clip = video(tmp_path / "a.mp4", color=(200, 200, 200))
    steps = [{"src": 0, "from": 1, "to": 1, "n": 8, "shake": [sx, sy], "at": at, "zoom": [1, 1.4]} for sx, sy in ((0.1, 0.1), (-0.1, -0.1)) for at in ([0, 0], [1, 1], [0.5, 0.5])]
    for f in drawn(edit_of(steps), [clip]):
        assert f.shape == (H, W, 3) and f.min() > 150


def test_a_shot_of_another_size_is_cut_to_the_film_without_stretching(tmp_path):
    clip = video(tmp_path / "wide.mp4", size=(320, 160), jump=0)
    (f,) = drawn(edit_of([{"src": 0, "from": 1, "to": 1, "n": 1}]), [clip])
    assert f.shape == (H, W, 3)
    # Same height as the film: the band on top keeps its height.
    assert f[5, 48].min() > 230 and f[H // 8 + 4, 5].max() < 200


def test_captions_show_only_in_their_frames(tmp_path):
    clip = video(tmp_path / "a.mp4")
    layer = np.zeros((H, W, 4), np.uint8)
    layer[100:110, 20:70] = (255, 255, 255, 255)
    edit = edit_of([{"src": 0, "from": 0, "to": 2, "n": 48}], captions=[{"layer": 0, "from": 10, "to": 20}])
    out = drawn(edit, [clip], [layer])
    seen = [bool(f[105, 40].min() > 250) for f in out]
    assert seen == [12 <= i < 20 for i in range(48)]  # two frames of fade in
    assert all(np.array_equal(f[:90], out[0][:90]) for f in out)


def test_the_same_edit_gives_the_same_pixels_and_another_seed_other_lines(tmp_path):
    clip = video(tmp_path / "a.mp4")
    raw = {"fps": 24, "width": W, "height": H, "steps": [{"src": 0, "from": 0, "to": 1, "n": 6, "lines": 1, "grade": 1}]}
    a, b, c = (drawn(montage.read_edit({**raw, "seed": s}, 1), [clip]) for s in (1, 1, 2))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not np.array_equal(a[0], c[0])


def test_only_two_shots_stay_in_memory(tmp_path):
    clips = [video(tmp_path / f"{i}.mp4", seconds=0.3) for i in range(4)]
    read = []

    def reader(i):
        read.append(i)
        return montage.read_frames(clips[i])

    order = [0, 1, 0, 1, 2, 1, 3, 0]
    edit = edit_of([{"src": s, "from": 0, "to": 0.1, "n": 2} for s in order])
    assert len(list(montage.film_frames(edit, reader, []))) == 16
    assert read == [0, 1, 2, 3, 0]


# Sound


def test_a_voice_lands_on_its_time_and_keeps_going_over_the_next_shot(tmp_path):
    a, b = video(tmp_path / "a.mp4", tone=(0.5, 1.5)), video(tmp_path / "b.mp4")
    edit = edit_of(
        [{"src": 0, "from": 0.3, "to": 1.0, "n": 17}, {"src": 1, "from": 0, "to": 1.5, "n": 36}],
        sounds=[{"src": 0, "at": 0, "from": 0.3, "seconds": 1.3, "gain": 1, "in": 0.02, "out": 0.02}, {"src": 1, "at": 0.7, "from": 0, "seconds": 1, "gain": 1}],
    )
    mix = montage.film_sound(edit, lambda i: montage.read_sound([a, b][i]), None)
    assert len(mix) == round(53 / 24 * 48000)
    level = [math.sqrt(float((mix[i : i + 480] ** 2).mean())) for i in range(0, len(mix) - 480, 480)]
    on = [i / 100 for i, v in enumerate(level) if v > 0.1]
    assert abs(on[0] - 0.2) < 0.04 and abs(on[-1] - 1.2) < 0.05


def test_music_goes_down_under_a_voice_and_comes_back(tmp_path):
    a = video(tmp_path / "a.mp4", seconds=6, tone=(2, 3))
    t = np.arange(48000 * 20) / 48000
    song = np.repeat((0.3 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)[:, None], 2, axis=1)
    edit = edit_of([{"src": 0, "from": 0, "to": 6, "n": 144}], sounds=[{"src": 0, "at": 0, "from": 0, "seconds": 6}], music={"start": 5, "gain": 1, "under": 0.3})
    mix = montage.film_sound(edit, lambda i: montage.read_sound(a), song)[:, 0]

    def low(at):  # only the music's 100 Hz
        x = mix[round(at * 48000) : round((at + 0.4) * 48000)]
        return abs(np.exp(-2j * np.pi * 100 * np.arange(len(x)) / 48000) @ x) * 2 / len(x)

    assert low(0.5) == pytest.approx(0.3, abs=0.03) and low(2.4) == pytest.approx(0.09, abs=0.03) and low(4.8) == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("kind", montage.EFFECTS)
def test_every_effect_is_a_clean_sound(kind):
    for seconds in (0.02, 0.4, 3):
        x = montage.effect(kind, seconds, 3)
        assert len(x) == round(seconds * 48000) and np.isfinite(x).all() and 0.99 < np.abs(x).max() <= 1.0001
        assert abs(x[-1]) < 0.02, "a click at the end"
        assert np.array_equal(x, montage.effect(kind, seconds, 3))


def test_a_loud_mix_never_clips_and_a_mute_film_has_no_track(tmp_path):
    edit = edit_of([{"src": 0, "from": 0, "to": 1, "n": 24}], effects=[{"kind": "hit", "at": 0.2, "seconds": 0.5, "gain": 4}] * 3)
    mix = montage.film_sound(edit, lambda i: None, None)
    assert 0.9 < np.abs(mix).max() <= 0.97
    assert montage.film_sound(edit_of([{"src": 0, "from": 0, "to": 1, "n": 24}], sounds=[{"src": 0, "at": 0, "from": 0, "seconds": 1}]), lambda i: None, None) is None


# The nodes


def run(folders, files, edit, layers=(), music=""):
    out = FramesEditFilm.execute(json.dumps(files), json.dumps(edit), json.dumps(list(layers)), music)
    path = str(folders / "film.mp4")
    out.result[0].save_to(path)
    return path


def test_the_film_node_writes_the_edit_with_sound(folders):
    video(folders / "output" / "a.mp4", tone=(0.2, 1))
    video(folders / "output" / "b é 'x'.mp4", color=(200, 30, 30))
    video(folders / "output" / "song.mp4", seconds=4, tone=(0, 4))
    Image.fromarray(np.zeros((H, W, 4), np.uint8)).save(folders / "input" / "c.png")
    edit = {
        "fps": 24, "width": W, "height": H, "seed": 1,
        "steps": [{"src": 0, "from": 0, "to": 1, "n": 24}, {"src": 1, "from": 0, "to": 1, "n": 24, "zoom": [1, 1.2]}],
        "sounds": [{"src": 0, "at": 0, "from": 0, "seconds": 1}], "effects": [{"kind": "low", "at": 1, "seconds": 0.5, "gain": 0.5}],
        "captions": [{"layer": 0, "from": 0, "to": 5}], "music": {"start": 1, "gain": 0.4, "under": 0.5},
    }
    path = run(folders, ["a.mp4 [output]", "b é 'x'.mp4 [output]"], edit, ["c.png"], "song.mp4 [output]")
    with av.open(path) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height, float(c.streams.video[0].average_rate)) == (W, H, 24)
        assert c.streams.video[0].codec_context.pix_fmt == "yuv420p"
    frames, _ = montage.read_frames(path)
    assert len(frames) == 48
    assert np.abs(frames[12][80, 48].astype(int) - (40, 90, 160)).max() < 12
    assert np.abs(frames[36][80, 48].astype(int) - (200, 30, 30)).max() < 12
    sound = montage.read_sound(path)
    assert abs(len(sound) / 48000 - 2) < 0.06 and np.abs(sound).max() > 0.1


def test_the_measure_node_returns_text(folders):
    video(folders / "output" / "a.mp4", seconds=0.5)
    out = FramesMeasureShots.execute(json.dumps(["a.mp4 [output]"]))
    assert json.loads(out.ui["text"][0])[0]["frames"] == 12


@pytest.mark.parametrize("name", ["../secret.mp4 [output]", "..\\secret.mp4 [output]", "missing.mp4 [output]", "C:/Windows/win.ini", "/etc/passwd"])
def test_files_outside_the_engine_folders_are_refused(folders, name):
    video(folders / "secret.mp4", seconds=0.2)
    for call in (lambda: FramesMeasureShots.execute(json.dumps([name])), lambda: FramesEditFilm.execute(json.dumps([name]), "{}")):
        with pytest.raises(Exception):
            call()


@pytest.mark.parametrize("names", ["", "x", "{}", "[1]", '[""]', "null"])
def test_a_wrong_list_of_files_is_refused(folders, names):
    with pytest.raises(ValueError):
        FramesMeasureShots.execute(names)


GOOD = {"fps": 24, "width": W, "height": H, "steps": [{"src": 0, "from": 0, "to": 1, "n": 4}]}


@pytest.mark.parametrize(
    "change",
    [
        {"steps": []}, {"steps": None}, {"fps": 0}, {"fps": float("nan")}, {"width": 97}, {"height": "160"}, {"seed": -1},
        {"steps": [{"src": 1, "from": 0, "to": 1, "n": 4}]}, {"steps": [{"src": 0, "from": 0, "to": 1, "n": 0}]}, {"steps": [{"src": True, "from": 0, "to": 1, "n": 1}]},
        {"steps": [{"src": 0, "from": 0, "to": 1, "n": 4, "flash": "red"}]}, {"steps": [{"src": 0, "from": 0, "to": 1, "n": 4, "zoom": [0.5, 1]}]},
        {"steps": [{"src": 0, "from": 0, "to": 1, "n": 4, "zoom": 2}]}, {"steps": [{"src": 0, "from": 0, "to": 1, "n": 3000}] * 7},
        {"captions": [{"layer": 0, "from": 0, "to": 2}]}, {"captions": {}}, {"sounds": [{"src": 0, "from": 0, "seconds": 1}]}, {"sounds": [3]},
        {"effects": [{"kind": "bang", "at": 0}]}, {"music": 3},
    ],
)
def test_a_wrong_edit_stops_before_anything_is_drawn(change):
    montage.read_edit(GOOD, 1)
    with pytest.raises(ValueError):
        montage.read_edit({**GOOD, **change}, 1)


def test_stopping_in_the_middle_leaves_no_file(folders, monkeypatch):
    video(folders / "output" / "a.mp4")
    calls = []

    def stop():
        calls.append(1)
        if len(calls) > 5:
            raise InterruptedError("stopped")

    monkeypatch.setattr("comfy.model_management.throw_exception_if_processing_interrupted", stop)
    with pytest.raises(InterruptedError):
        FramesEditFilm.execute(json.dumps(["a.mp4 [output]"]), json.dumps({**GOOD, "steps": [{"src": 0, "from": 0, "to": 2, "n": 48}]}))
    assert os.listdir(folders / "temp") == []


def test_a_shot_made_again_under_the_same_name_is_not_taken_from_the_cache(folders):
    p = folders / "output" / "a.mp4"
    names = json.dumps(["a.mp4 [output]"])
    video(p, seconds=0.5)
    before = FramesEditFilm.fingerprint_inputs(names, "{}")
    assert before == FramesEditFilm.fingerprint_inputs(names, "{}") != FramesEditFilm.fingerprint_inputs(names, "[]")
    video(p, seconds=1)
    assert FramesEditFilm.fingerprint_inputs(names, "{}") != before


def test_opposite_stereo_channels_are_as_loud_as_equal_ones():
    x = (np.sin(2 * np.pi * 440 * np.arange(48000) / 48000) * 0.4).astype(np.float32)
    same, opposite = montage.loudness(np.stack([x, x], 1)), montage.loudness(np.stack([x, -x], 1))
    assert same == opposite and min(same) > 0.25
    assert montage.loudness(np.stack([x, x * 0], 1))[10] == pytest.approx(same[10] / math.sqrt(2), abs=1e-3)
    assert max(montage.loudness(np.zeros((48000, 2), np.float32))) == 0


def test_a_hold_can_be_as_long_as_the_film():
    one = {"src": 0, "from": 0, "to": 0, "n": 3001}
    assert edit_of([one]).frames == 3001
    with pytest.raises(ValueError):
        edit_of([{**one, "n": montage.MAX_FRAMES + 1}])
