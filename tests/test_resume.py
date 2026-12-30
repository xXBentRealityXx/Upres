"""Exports that stop and carry on."""

import json
import threading
from fractions import Fraction

import numpy as np
import pytest

from upres import ffmpeg, pipeline, unfinished
from upres.pipeline import Cancelled, Paused, Settings, process

FAST = {"codec": "h264", "hardware": False, "quality": "best"}
# A bar that moves a little each frame, on a texture that moves too, with sound.
MOVING = ["-f", "lavfi", "-i", "testsrc2=s=320x180:r={rate}:d=4", "-f", "lavfi", "-i", "color=white:s=6x180:r={rate}:d=4",
          "-f", "lavfi", "-i", "sine=f=440:d=4", "-filter_complex", "[0]eq=contrast=0.6:brightness=0.1[a];[a][1]overlay=x=n*2[v]", "-map", "[v]", "-map", "2:a"]


@pytest.fixture
def moving(make):
    def build(rate="25", suffix="mp4", *extra):
        codec = ["-c:v", "mpeg2video", "-qscale:v", "2", "-bf", "2"] if suffix in ("ts", "mpg", "vob") else ["-c:v", "libx264", "-crf", "8"]
        return make(f"moving{rate.replace('/', '-')}.{suffix}", *(a.format(rate=rate) for a in MOVING), *codec, "-pix_fmt", "yuv420p", *extra)
    return build


@pytest.fixture
def short(moving, make):
    """The same, but 2 seconds."""
    def build(rate, suffix):
        return make(f"short{rate.replace('/', '-')}.{suffix}", "-i", moving(rate, "mkv"), "-t", "2", "-c:a", "aac",
                    *(["-c:v", "mpeg2video", "-qscale:v", "2", "-bf", "2"] if suffix == "ts" else ["-c:v", "libx264", "-crf", "8"]))
    return build


def in_parts(clip, target, settings, stops, **options):
    """Export, pausing whenever one of ``stops`` frames is reached."""
    count = [0]
    for _ in range(len(stops) + 1):
        pause = threading.Event()

        def look(*_a, pause=pause):
            count[0] += 1
            if count[0] in stops:
                pause.set()
        try:
            return process(clip, target, settings, on_frame=look, pause=pause, **options)
        except Paused:
            assert unfinished.Unfinished.frames.fget(type("", (), {"state": unfinished.read(unfinished.folder_for(target))})) in (count[0], count[0] + 1)
            assert not target.exists()
    raise AssertionError("never finished")


def times(path):
    out, _ = ffmpeg.run(["-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
                        tool_name="ffprobe")
    return sorted(float(t.strip(",")) for t in out.split())


@pytest.mark.parametrize("changes, rate, suffix", [
    ({}, "24000/1001", "mp4"),
    ({"denoise": 0.6, "auto_color": 1.0, "grain": 0.4, "flicker": 0.4, "model": "general", "size": "1x", "end": 1.2}, "25", "mp4"),
    ({"model": "video", "size": "1x", "end": 1.2}, "25", "mkv"),
    ({"fps": "60", "slow": 2, "end": 0.6, "codec": "ffv1"}, "25", "mp4"),
    ({"stabilize": 0.6}, "25", "mp4"),
    ({"banding": 0.8, "screen_color": 1.0}, "25", "mp4"),
    ({"start": 0.51, "end": 1.93}, "30", "mp4"),
    ({"deblock": 0.5}, "25", "ts"),
    ({"codec": "ffv1"}, "30000/1001", "mp4"),
    ({"codec": "h265"}, "25", "mp4"),
    ({"codec": "prores"}, "25", "avi"),
    ({"codec": "av1"}, "25", "mp4"),
])
def test_the_joins_do_not_show(short, tmp_path, decode, changes, rate, suffix):
    clip = short(rate, suffix)
    settings = Settings.parse({**FAST, "model": "none", "size": "1x", **changes})
    name = "x." + ffmpeg.CODECS[settings.codec].extension
    (tmp_path / "a").mkdir()
    whole = process(clip, tmp_path / "a" / name, settings)
    parted = in_parts(clip, tmp_path / name, settings, {9, 25})
    assert not (tmp_path / (name + ".part")).exists()
    a, b = decode(whole), decode(parted)
    assert len(a) == len(b) >= 30
    gap = lambda x, y: float(np.abs(x.astype(int) - y).mean())  # noqa: E731
    assert max(map(gap, a, b)) < 2.5
    # Every picture is in its place: none looks more like the one before or after.
    assert all(gap(a[i], b[i]) <= 0.05 + min(gap(a[i], b[i - 1]), gap(a[i], b[i + 1])) for i in range(1, len(a) - 1))
    # Evenly spaced pictures, and sound of the same length.
    step = 1 / float(ffmpeg.probe(str(parted)).fps)
    allowed = 0.0011 if name.endswith("mkv") else 0.0001
    assert np.abs(np.diff(times(parted)) - step).max() <= allowed
    assert np.allclose(times(whole), times(parted), atol=allowed)
    assert ffmpeg.probe(str(whole)).audio == ffmpeg.probe(str(parted)).audio
    assert ffmpeg.probe(str(parted)).duration == pytest.approx(ffmpeg.probe(str(whole)).duration, abs=0.05)


def test_unusual_names(moving, tmp_path):
    folder = tmp_path / "it's #1 & 100% [new]"
    folder.mkdir()
    clip = folder / "Clip #20 é%20d.mp4"
    clip.write_bytes(open(moving(), "rb").read())
    target = process(str(clip), folder / "Clip #20 é%20d_clean.mp4", Settings(model="none", size="1x", **FAST))
    assert ffmpeg.probe(target).frames == 100 and sorted(f.name for f in folder.iterdir()) == sorted([clip.name, target.name])


def test_skipping_frames_gives_the_ones_that_follow(moving):
    for suffix, mode in (("mp4", "off"), ("mkv", "off"), ("ts", "off"), ("avi", "off"), ("mp4", "double"), ("mp4", "telecine")):
        info, cleanup = ffmpeg.probe(moving("30000/1001", suffix)), ffmpeg.Cleanup(mode)
        whole = list(ffmpeg.Decoder(info, cleanup, start=0.4, duration=3.0))
        rest = list(ffmpeg.Decoder(info, cleanup, start=0.4, duration=3.0, first=33))
        assert len(rest) == len(whole) - 33, (suffix, mode)
        # The first few may differ, because deinterlacing has not seen what came before.
        assert all(np.abs(a.astype(int) - b).mean() < 0.5 for a, b in zip(whole[36:], rest[3:])), (suffix, mode)


def test_pieces_are_finished_while_it_works(moving, tmp_path, monkeypatch, decode):
    monkeypatch.setattr(pipeline, "PIECE_SECONDS", 0)
    seen = []

    def look(*_):
        folder = tmp_path / "x.mp4.part"
        seen.append(len(unfinished.read(folder)["pieces"]))

    settings = Settings.parse({**FAST, "model": "none", "size": "1x", "end": 1.0})
    out = process(moving(), tmp_path / "x.mp4", settings, on_frame=look)
    assert max(seen) > 5 and len(decode(out)) == 25
    assert np.abs(np.diff(times(out)) - 0.04).max() < 1e-4


def test_a_crash_loses_only_the_piece_it_was_in(moving, tmp_path, monkeypatch, decode):
    """Nothing gets to clean up: the folder is put back as it was in the middle of the work."""
    import shutil
    monkeypatch.setattr(pipeline, "PIECE_SECONDS", 0)
    folder, copy, count = tmp_path / "x.mp4.part", tmp_path / "copy", [0]

    def look(*_):
        count[0] += 1
        if count[0] == 50:
            shutil.copytree(folder, copy)

    settings = Settings.parse({**FAST, "model": "none", "size": "1x"})
    whole = decode(process(moving(), tmp_path / "x.mp4", settings, on_frame=look))
    (tmp_path / "x.mp4").unlink()
    copy.rename(folder)
    (folder / "piece-99999.mp4").write_bytes(b"half")
    count = [100]
    again = decode(process(moving(), tmp_path / "x.mp4", settings, on_frame=look))
    assert 100 + 100 - 50 <= count[0] < 100 + 100 - 20
    assert len(again) == 100 and all(np.abs(a.astype(int) - b).mean() < 2 for a, b in zip(whole, again))


def test_changed_settings_or_video_start_over(moving, tmp_path):
    clip, target = moving(), tmp_path / "x.mp4"
    base = {**FAST, "model": "none", "size": "1x"}
    for settings, expected in ((base, 0), (base, 1), ({**base, "sharpen": 0.5}, 0)):
        pause = threading.Event()
        with pytest.raises(Paused):
            process(clip, target, Settings.parse(settings), pause=pause, on_frame=lambda *_, p=pause: p.set())
        state = unfinished.read(tmp_path / "x.mp4.part")
        assert len(state["pieces"]) == expected + 1


def test_pausing_before_the_first_frame(moving, tmp_path):
    pause = threading.Event()
    pause.set()
    settings = Settings.parse({**FAST, "model": "none"})
    with pytest.raises(Paused):
        process(moving(), tmp_path / "x.mp4", settings, pause=pause)
    assert process(moving(), tmp_path / "x.mp4", settings).exists()


def test_cancelling_a_continued_export_deletes_it(moving, tmp_path):
    pause, cancel = threading.Event(), threading.Event()
    settings = Settings.parse({**FAST, "model": "none"})
    with pytest.raises(Paused):
        process(moving(), tmp_path / "x.mp4", settings, pause=pause, on_frame=lambda *_: pause.set())
    with pytest.raises(Cancelled):
        process(moving(), tmp_path / "x.mp4", settings, cancel=cancel, on_frame=lambda *_: cancel.set())
    assert not list(tmp_path.iterdir())


def test_a_full_disk_keeps_the_work(moving, tmp_path, monkeypatch):
    real = pipeline.shutil.disk_usage
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: real(p)._replace(free=10))
    settings = Settings.parse({**FAST, "model": "none"})
    with pytest.raises(ffmpeg.FFmpegError, match="too full"):
        process(moving(), tmp_path / "x.mp4", settings)
    monkeypatch.undo()
    seen = []
    process(moving(), tmp_path / "x.mp4", settings, on_frame=lambda *_: seen.append(1))
    assert not seen and (tmp_path / "x.mp4").exists()


def test_repaired_sound_and_measurements_are_kept(moving, tmp_path, monkeypatch):
    clip, target = moving(), tmp_path / "x.mp4"
    settings = Settings.parse({**FAST, "model": "none", "size": "1x", "hiss": 0.5, "stabilize": 0.5})
    pause = threading.Event()
    with pytest.raises(Paused):
        process(clip, target, settings, pause=pause, on_frame=lambda *_: pause.set())
    assert {"sound-0.flac", "camera.npz", "state.json"} <= {p.name for p in (tmp_path / "x.mp4.part").iterdir()}
    monkeypatch.setattr(pipeline.audio, "clean", None)
    monkeypatch.setattr(pipeline, "_corrections", None)
    process(clip, target, settings)
    assert len(ffmpeg.probe(str(target)).audio) == 1


def test_other_files_in_the_folder_are_never_deleted(tmp_path):
    folder = tmp_path / "x.mp4.part"
    folder.mkdir()
    (folder / "holiday.mp4").write_bytes(b"mine")
    (folder / "state.json").write_text("{oops")
    work = unfinished.Unfinished(folder, {"settings": {}})
    work.clear()
    assert [p.name for p in folder.iterdir()] == ["holiday.mp4"]


def test_settings_that_are_new_do_not_undo_older_exports(tmp_path):
    first = unfinished.Unfinished(tmp_path / "x.mp4.part", {"settings": {"a": 1}})
    (first.folder / "piece-00000.mp4").write_bytes(b"x")
    first.add(first.folder / "piece-00000.mp4", 7, None)
    assert unfinished.Unfinished(tmp_path / "x.mp4.part", {"settings": {"a": 1, "new": 0}}, {"new": 0}).frames == 7
    assert unfinished.Unfinished(tmp_path / "x.mp4.part", {"settings": {"a": 1, "new": 2}}, {"new": 0}).frames == 0
    assert json.loads((first.folder / "state.json").read_text())["pieces"] == []


def test_grain_does_not_depend_on_where_it_started():
    from upres.temporal import Grain
    flat = np.full((64, 64, 3), 100, np.uint8)
    a, b = Grain(1, 64, 64), Grain(1, 64, 64)
    list(map(lambda i: a(flat, i), range(5)))
    assert np.array_equal(a(flat, 5), b(flat, 5)) and not np.array_equal(b(flat, 4), b(flat, 5))


def test_retiming_from_the_middle():
    from upres.motion import Retimer
    frames = [np.full((8, 8, 3), i, np.uint8) for i in range(40)]
    step = Fraction(5, 12)
    make = lambda first: [int(p[0, 0, 0]) for r in [Retimer(step, None, first)] for f in frames[first:] for p, _ in r.push(f, f)]  # noqa: E731
    whole = make(0)
    assert make(13) == whole[-len(make(13)):] and len(make(13)) >= 60


def test_the_same_command_finds_its_unfinished_work(moving, tmp_path):
    clip, settings = moving(), Settings.parse({**FAST, "model": "none"})
    target, pause = pipeline.default_target(clip, settings, tmp_path), threading.Event()
    with pytest.raises(Paused):
        process(clip, target, settings, pause=pause, on_frame=lambda *_: pause.set())
    assert pipeline.default_target(clip, settings, tmp_path) == target
    assert pipeline.default_target(clip, Settings.parse({**FAST, "model": "none", "sharpen": 0.1}), tmp_path) != target


def test_mkv_from_the_command_line(moving, tmp_path, monkeypatch):
    """Any of the three file types can hold any format, also with a name that is relative."""
    monkeypatch.chdir(tmp_path)
    settings = Settings.parse({"model": "none", "size": "1x", "hardware": False, "end": 0.8})
    assert len(times(process(moving(), "x.mkv", settings))) == 20
