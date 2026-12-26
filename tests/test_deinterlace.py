"""Rebuilding interlaced lines. The drawing network is replaced by one that only averages, the other one is real."""

import json

import numpy as np
import pytest

from upres import analyze, deinterlace, engine, ffmpeg, models, pipeline
from upres.pipeline import Settings, process

EXACT = {"model": "none", "size": "1x", "codec": "ffv1", "hardware": False, "ai_deinterlace": True}


@pytest.fixture(autouse=True)
def lines(monkeypatch, tmp_path):
    raw = np.zeros(13_574_928 // 4, "<f4")
    raw.tofile(tmp_path / "lines.bin")
    other = models.fetch
    monkeypatch.setattr(models, "fetch", lambda w, progress=None: tmp_path / "lines.bin" if w is models.LINES else other(w, progress))
    engine.forget_networks()
    yield
    engine.forget_networks()


MOVING = "testsrc2=s=160x480:r=50:d=0.8"


@pytest.fixture
def tape(make):
    def build(name="tape.mkv", scan="tff", source=MOVING):
        return make(name, "-f", "lavfi", "-i", source, "-vf", f"format=yuv444p,interlace=scan={scan}:lowpass=0", "-c:v", "ffv1",
                    "-field_order", "tt" if scan == "tff" else "bb")
    return build


def read(path, mode="double", top=True, turn=0, crop="", **window):
    decoder = deinterlace.decode(ffmpeg.framed(ffmpeg.probe(path), turn, crop), ffmpeg.Cleanup(mode, top, 0.0, True), device="cpu", **window)
    assert isinstance(decoder, deinterlace.Decoder)
    try:
        return list(decoder)
    finally:
        decoder.close()


@pytest.mark.parametrize("scan", ["tff", "bff"])
def test_recorded_lines_stay_as_they_are(tape, make, decode, scan):
    truth = decode(make("truth.mkv", "-f", "lavfi", "-i", MOVING, "-pix_fmt", "yuv444p", "-c:v", "ffv1"))
    top = scan == "tff"
    made = read(tape(f"{scan}.mkv", scan), top=top)
    assert len(made) == 40 and made[0].shape == (480, 160, 3)
    for number in (0, 1, 24, 25, 39):
        lines = slice(0 if top == (number % 2 == 0) else 1, None, 2)
        assert np.abs(made[number][lines].astype(int) - truth[number][lines]).max() <= 1
    if not top:
        return
    single = read(tape(f"{scan}.mkv", scan), "on", top)
    assert len(single) == 20 and all(np.array_equal(a, b) for a, b in zip(single, made[::2]))
    deep = read(tape(f"{scan}.mkv", scan), "on", top, bits=16)
    assert deep[5].dtype == np.uint16 and np.abs(deep[5] / 257 - single[5]).mean() < 1


def test_what_stands_still_comes_back_sharp(make, tape, decode):
    """A still picture has all its lines, in two fields, however bad the drawn ones are."""
    source = "testsrc=s=160x480:r=50:d=0.2,noise=alls=40:allf=p,trim=end_frame=1,loop=9:1"
    truth = decode(make("still.mkv", "-f", "lavfi", "-i", source, "-pix_fmt", "yuv444p", "-c:v", "ffv1"))[0]
    made = read(tape("stilltape.mkv", "tff", source))[4]
    assert np.abs(made.astype(int) - truth).mean() < 2.5
    network = deinterlace.get_network("cpu")
    alone = deinterlace.draw(truth, True, network)[..., :3] * 255
    assert np.abs(made.astype(float) - truth).mean() < 0.3 * np.abs(alone - truth).mean()


@pytest.mark.parametrize("mode", ["on", "double"])
def test_starting_later_gives_the_same_frames(tape, mode):
    every = read(tape(), mode)
    for first in (1, 9):
        rest = read(tape(), mode, first=first)
        assert len(rest) == len(every) - first
        assert all(np.array_equal(a, b) for a, b in zip(rest, every[first:]))
    rate = 25 if mode == "on" else 50
    for number in (6, 9):      # as parts and previews enter; the first ones have not seen what came before
        some = read(tape(), mode, start=(number - 0.25) / rate, duration=8 / rate)
        assert len(some) in (8, 9)
        assert all(np.array_equal(a, b) for a, b in zip(some[2:4], every[number + 2:number + 4]))


def test_turned_and_cropped_afterwards(tape):
    plain = read(tape(), "on")
    turned = read(tape(), "on", turn=90, crop="0,0.5,0.5,1")
    assert np.array_equal(turned[4], np.rot90(plain[4], -1)[80:, :240])


def test_scenes_do_not_leak_into_each_other():
    network = deinterlace.get_network("cpu")
    white, black = np.ones((32, 64, 4), np.float32), np.zeros((32, 64, 4), np.float32)
    decoder = object.__new__(deinterlace.Decoder)
    decoder._top_first, decoder._network, decoder._frame, decoder.dtype = True, network, None, np.dtype(np.uint8)
    out = decoder._finish([(white, 0), (white, 0), (black, 1), (black, 1), (black, 1)], 2)
    assert out.max() == 0


def test_exports_and_previews(tape):
    clip = tape()
    info = ffmpeg.probe(clip)
    assert analyze.detect_interlacing(info) == ("on", True)
    assert analyze.analyze(info)["settings"]["ai_deinterlace"]
    every = read(clip)
    before, after = pipeline.preview_frame(info, 0.3, Settings.parse(EXACT | {"deinterlace": "double"}))
    assert np.array_equal(after, every[15]) and not np.array_equal(before, after)


def test_parts_and_double_rate(tape, decode, tmp_path):
    clip, plan = tape(), json.dumps([[0, 0.2, {}], [0.2, 0.4, {"sharpen": 0.5}], [0.6, 2, {}]])
    chosen = EXACT | {"deinterlace": "double"}
    whole = decode(process(clip, tmp_path / "whole.mkv", Settings.parse(chosen)))
    made = decode(process(clip, tmp_path / "parts.mkv", Settings.parse(chosen | {"parts": plan})))
    assert len(whole) == 40 and len(made) == 30
    assert all(np.array_equal(made[i], whole[i]) for i in range(8))
    assert all(np.array_equal(made[23 + i], whole[33 + i]) for i in range(7))


def test_no_effect_without_interlacing(make, decode, tmp_path):
    clip = make("progressive.mkv", "-f", "lavfi", "-i", "mandelbrot=s=160x480:r=25", "-t", "1", "-pix_fmt", "yuv444p", "-c:v", "ffv1")
    info = ffmpeg.probe(clip)
    assert not pipeline.make_plan(info, Settings.parse(EXACT)).cleanup.ai
