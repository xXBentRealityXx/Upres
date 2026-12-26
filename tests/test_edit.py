"""Cutting, cropping, turning, scenes with their own settings, and joining."""

import json
import shutil
import subprocess
import threading
from fractions import Fraction

import numpy as np
import pytest

from upres import edit, ffmpeg, pipeline, unfinished
from upres.pipeline import Cancelled, Paused, Settings, SettingsError, process

EXACT = {"model": "none", "size": "1x", "codec": "ffv1", "hardware": False}


@pytest.fixture
def counted(make):
    """Every frame is a little brighter than the one before, and the sound gets louder every second."""
    def build(name="counted.mkv", rate="25", seconds=4, size="96x64", sound=True, first=16):
        inputs = ["-f", "lavfi", "-i", f"color=black:s={size}:r={rate}:d={seconds},format=yuv444p,geq=lum={first}+2*N:cb=128:cr=128"]
        if sound:
            inputs += ["-f", "lavfi", "-i", f"aevalsrc=0.1*(1+floor(t))*sin(2*PI*441*t):s=48000:d={seconds}"]
        return make(name, *inputs, "-c:v", "ffv1", *(["-c:a", "pcm_s16le"] if sound else []))
    return build


def frames(path):
    decoder = ffmpeg.Decoder(ffmpeg.probe(str(path)), ffmpeg.Cleanup())
    try:
        return list(decoder)
    finally:
        decoder.close()


def numbers(path, first=16):
    """Which frames these are."""
    return [round((int(f[f.shape[0] // 2, f.shape[1] // 2, 1]) * 219 / 255 + 16 - first) / 2) for f in frames(path)]


def loudness(path, rate=48000):
    raw = subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4")


def level(sound, start, end, rate=48000):
    """The size of the wave, in the steps that ``counted`` uses."""
    return round(float(np.sqrt(2 * np.mean(sound[int(start * rate):int(end * rate)] ** 2))) * 10, 1)


def parts(*entries):
    return json.dumps([[a, b, own] for a, b, own in entries])


# --- parts ---

def test_leaves_out_the_middle(counted, tmp_path):
    out = process(counted(), tmp_path / "out.mkv", Settings.parse(EXACT | {"parts": parts((0, 1, {}), (2, 3.2, {}))}))
    assert numbers(out) == [*range(25), *range(50, 80)]
    sound = loudness(out)
    assert abs(len(sound) - 2.2 * 48000) <= 48     # exactly as long as the picture
    assert level(sound, 0.1, 0.9) == 1 and level(sound, 1.1, 1.9) == 3 and level(sound, 2.05, 2.15) == 4
    assert not unfinished.folder_for(out).exists()


def test_scenes_have_their_own_settings_and_lose_nothing(counted, tmp_path):
    clip = counted("scenes.mkv", "30000/1001")
    plan = parts((0, 1.3, {}), (1.3, 2.5, {"brightness": 0.5}), (2.5, 9, {}))
    seen = []
    out = process(clip, tmp_path / "out.mkv", Settings.parse(EXACT | {"depth": "10", "parts": plan}), on_frame=lambda _p, _b, at: seen.append(at))
    plain = frames(process(clip, tmp_path / "plain.mkv", Settings.parse(EXACT | {"depth": "10"})))
    result = frames(out)
    assert len(result) == len(plain) == 120
    brighter = [i for i, (a, b) in enumerate(zip(result, plain)) if a.mean() > b.mean() + 3]
    assert brighter == list(range(39, 75))
    assert all(np.array_equal(result[i], plain[i]) for i in range(120) if i not in brighter)
    # Nothing was cut, so the sound is the original one.
    assert np.array_equal(loudness(out), loudness(clip))
    assert np.allclose(seen, np.arange(120) * 1.001 / 30, atol=0.01)


def test_equal_neighbours_are_made_in_one_go(counted):
    info = ffmpeg.probe(counted())
    settings = Settings.parse(EXACT | {"parts": parts((0, 1, {}), (1, 2, {}), (2, 3, {"grain": 0.1}), (3, 4, {"grain": 0.1}))})
    made = edit.expand([edit.Clip(info, settings)])
    assert [(c.settings.start, c.settings.end, c.settings.grain) for c in made] == [(0, 2, 0), (2, 0, 0.1)]


@pytest.mark.parametrize("stops", [[3], [30], [55], [10, 26, 60]])
def test_carries_on_between_parts(counted, tmp_path, stops):
    settings = Settings.parse(EXACT | {"grain": 0.2, "hiss": 0.3, "parts": parts((0, 1, {}), (1.6, 2.6, {"sharpen": 0.4}), (3, 4, {}))})
    whole, target, count = process(counted(), tmp_path / "whole.mkv", settings), tmp_path / "out.mkv", [0]
    for _ in range(len(stops) + 1):
        pause = threading.Event()

        def look(*_a, pause=pause):
            count[0] += 1
            if count[0] in stops:
                pause.set()
        try:
            process(counted(), target, settings, on_frame=look, pause=pause)
            break
        except Paused:
            assert unfinished.finished_frames(unfinished.folder_for(target)) in (count[0], count[0] + 1)
    assert count[0] <= 75 + len(stops)     # nothing was made twice
    assert len(frames(target)) == 75
    assert all(np.array_equal(a, b) for a, b in zip(frames(whole), frames(target), strict=True))
    assert np.array_equal(loudness(whole), loudness(target))
    assert not unfinished.folder_for(target).exists()


def test_cancelling_removes_every_part(counted, tmp_path):
    cancel, target = threading.Event(), tmp_path / "out.mkv"
    settings = Settings.parse(EXACT | {"parts": parts((0, 1, {}), (2, 3, {}))})
    with pytest.raises(Cancelled):
        process(counted(), target, settings, cancel=cancel, on_frame=lambda *_a: cancel.set())
    assert list(tmp_path.iterdir()) == []


def test_new_frame_rates_and_slow_motion_add_up(counted, tmp_path):
    from upres import motion
    chosen = EXACT | {"parts": parts((0, 0.52, {}), (1, 1.52, {}), (2, 2.52, {}))}
    out = process(counted(), tmp_path / "out.mkv", Settings.parse(chosen | {"fps": "30"}))
    assert len(frames(out)) == round(3 * 0.52 * 30)
    slow = process(counted(), tmp_path / "slow.mkv", Settings.parse(chosen | {"slow": 2}))
    assert len(frames(slow)) == 2 * 39 and abs(len(loudness(slow)) / 48000 - 3.12) < 0.05
    assert motion


@pytest.mark.parametrize("text, why", [("[", "could not be read"), ("[]", "nothing to export"), ("[[2, 1, {}]]", "end after"),
                                       ('[[0, 1, {"codec": "av1"}]]', "cannot differ"), ('[[0, 1, {"grain": 7}]]', "grain")])
def test_bad_parts_are_refused(text, why):
    with pytest.raises(SettingsError, match=why):
        Settings.parse({"parts": text})


def test_part_at_a_position():
    settings = Settings.parse({"grain": 0.1, "parts": parts((0, 1, {}), (1, 2, {"grain": 0.5}))})
    assert [edit.at(settings, t).grain for t in (0.5, 1, 1.9, 5)] == [0.1, 0.5, 0.5, 0.1]
    assert edit.at(settings, 1).parts == ""


# --- joining ---

def test_joins_different_videos(counted, tmp_path):
    first = counted()
    other = counted("tall.mkv", "50", 2, "64x128", sound=False)
    clips = [edit.Clip(p, Settings.parse(EXACT | changes)) for p, changes in ((first, {"start": 1.0, "end": 2.0}), (other, {}), (first, {"end": 1.0}))]
    out = process(clips, tmp_path / "out.mkv")
    info, made = ffmpeg.probe(str(out)), numbers(out)
    assert (info.width, info.height, info.fps) == (96, 64, 25)
    assert made == [*range(25, 50), *range(0, 100, 2), *range(25)]
    picture = frames(out)[30]      # as high as fits, with bars beside it
    assert picture[:, :32].max() < 3 and picture[:, 64:].max() < 3 and picture[:, 33:63].min() > 0
    sound = loudness(out)
    assert [level(sound, *t) for t in ((0.1, 0.9), (1.1, 2.9), (3.1, 3.9))] == [2, 0, 1]
    assert abs(len(sound) - 4 * 48000) <= 48


def test_joined_parts_do_not_drift(counted, tmp_path):
    clip = counted("ntsc.mkv", "30000/1001", 3)
    pieces = [(i * 0.25, i * 0.25 + 0.11, {}) for i in range(11)]
    out = process(clip, tmp_path / "out.mkv", Settings.parse(EXACT | {"parts": parts(*pieces)}))
    count = len(frames(out))
    assert count == sum(round(b * 30 / 1.001) - round(a * 30 / 1.001) for a, b, _ in pieces)
    assert abs(len(loudness(out)) / 48000 - count * 1.001 / 30) < 0.001


def test_hdr_and_standard_video_cannot_be_joined(counted, make, tmp_path):
    bright = make("hdr.mkv", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=25:d=1", "-pix_fmt", "yuv420p10le", "-c:v", "ffv1",
                  "-color_trc", "smpte2084", "-color_primaries", "bt2020", "-colorspace", "bt2020nc")
    with pytest.raises(SettingsError, match="HDR"):
        process([edit.Clip(p, Settings.parse(EXACT)) for p in (counted(), bright)], tmp_path / "out.mkv")
    assert list(tmp_path.iterdir()) == []


# --- shape ---

@pytest.fixture
def pattern(make):
    return make("pattern.mkv", "-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=1", "-pix_fmt", "yuv444p", "-c:v", "ffv1")


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_turns_and_crops(pattern, tmp_path, turn):
    out = process(pattern, tmp_path / "out.mkv", Settings.parse(EXACT | {"turn": turn, "crop": "0.25,0.125,1,0.75"}))
    whole = [np.rot90(f, -turn // 90) for f in frames(pattern)]
    height, width = whole[0].shape[:2]
    expected = [f[round(height * 0.125):round(height * 0.75), round(width * 0.25):] for f in whole]
    got = frames(out)
    assert got[0].shape == expected[0].shape and len(got) == 25
    assert max(np.abs(a.astype(int) - b).max() for a, b in zip(got, expected)) <= 2
    info = ffmpeg.framed(ffmpeg.probe(pattern), turn, "0.25,0.125,1,0.75")
    still = ffmpeg.still(info, 0)
    assert still[:2] == b"\xff\xd8"
    before, after = pipeline.preview_frame(ffmpeg.probe(pattern), 0.5, Settings.parse(EXACT | {"size": "2x", "turn": turn, "crop": "0.25,0.125,1,0.75"}))
    assert before.shape == expected[0].shape and after.shape[0] == 2 * before.shape[0]


def test_pixels_that_are_not_square(make):
    info = ffmpeg.probe(make("dvd.mkv", "-f", "lavfi", "-i", "testsrc2=s=720x576:r=25:d=1,setsar=16/15", "-c:v", "ffv1"))
    assert (info.display_width, info.display_height) == (768, 576)
    half = ffmpeg.framed(info, 0, "0,0.25,0.5,0.75")
    assert (half.width, half.height, half.display_width, half.display_height) == (360, 288, 384, 288)
    turned = ffmpeg.framed(info, 90)
    assert (turned.width, turned.height, turned.display_width, turned.display_height) == (576, 720, 576, 768)
    assert ffmpeg.framed(turned, 0) == info       # always from the original


@pytest.mark.parametrize("crop", ["0,0,1", "0.5,0,0.4,1", "0,0,1,1.2", "a,b,c,d"])
def test_bad_crops_are_refused(crop):
    with pytest.raises(SettingsError, match="crop"):
        Settings.parse({"crop": crop})


def test_finds_black_bars(make, pattern):
    barred = make("bars.mkv", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=3", "-vf", "pad=320:240:0:30,noise=alls=6:allf=t", "-pix_fmt", "yuv420p", "-c:v", "ffv1")
    left, top, right, bottom = map(float, edit.find_bars(ffmpeg.probe(barred)).split(","))
    assert (left, right) == (0, 1) and 30 <= top * 240 <= 33 and 207 <= bottom * 240 <= 210
    assert edit.find_bars(ffmpeg.probe(pattern)) == ""
    dark = make("dark.mkv", "-f", "lavfi", "-i", "color=black:s=320x180:r=25:d=1", "-c:v", "ffv1")
    assert edit.find_bars(ffmpeg.probe(dark)) == ""


def test_finds_cuts(make):
    clip = make("cuts.mkv", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=2", "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=25", "-f", "lavfi", "-i", "smptebars=s=320x180:r=25:d=1",
                "-filter_complex", "[1]trim=duration=1.4,setpts=PTS-STARTPTS[m];[0][m][2]concat=n=3", "-t", "4.4", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p")
    told = []
    assert edit.find_cuts(ffmpeg.probe(clip), told.append) == [2.0, 3.4]
    assert told and max(told) <= 1


def test_unfinished_exports_from_before_still_match(counted):
    """An update must not throw away what an older version had done."""
    info, settings = ffmpeg.probe(counted()), Settings.parse(EXACT)
    made = unfinished.identity(info, settings, pipeline.make_plan(info, settings))["made"]
    assert made == [96, 64, str(Fraction(25)), str(Fraction(25)), 1, 8, 8, "off", True, 0.0]


def test_command_line(make, tmp_path, capsys):
    from upres import cli
    clip = make("cli.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=2", "-vf", "pad=320:240:0:30", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p")
    other = str(shutil.copy(clip, tmp_path / "other.mp4"))
    common = ["--model", "none", "--size", "1x", "--codec", "ffv1", "--software"]
    assert cli.main(["run", clip, "-o", str(tmp_path / "kept.mkv"), "--keep", "0:00.2-0:00.6", "--keep", "1-1.4", "--crop", "auto", "--turn", "90", "--ghosting", *common]) == 0
    kept = ffmpeg.probe(tmp_path / "kept.mkv")
    assert kept.height == 320 and 176 <= kept.width <= 184 and abs(kept.duration - 0.8) < 0.01
    assert cli.main(["run", clip, other, "--join", "-o", str(tmp_path / "joined.mkv"), *common]) == 0
    assert abs(ffmpeg.probe(tmp_path / "joined.mkv").duration - 4) < 0.01
    capsys.readouterr()
    assert cli.main(["run", clip, "--keep", "nonsense", *common]) == 1 and "--keep" in capsys.readouterr().err


def test_black_bars_do_not_hide_cuts():
    from upres.color import is_cut
    rng = np.random.default_rng(0)
    a, b = (np.pad(rng.random((8, 32)).astype(np.float32), ((5, 5), (0, 0))) for _ in range(2))
    assert is_cut(a, b) and not is_cut(a, a * 0.8)
