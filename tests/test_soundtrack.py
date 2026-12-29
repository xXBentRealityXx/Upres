"""Another recording of the same sound, lined up with a video."""

import dataclasses
import json
import subprocess

import numpy as np
import pytest

from test_server import SETTINGS, call, wait  # noqa: F401  (fixture)
from upres import audio, cli, edit, ffmpeg, soundtrack
from upres.pipeline import Settings, SettingsError, process

RATE = audio.RATE
EXACT = {"model": "none", "size": "1x", "codec": "ffv1"}


def tune(seconds, seed, pause=0.03):
    """Notes of an unknown tune, each with a sudden start and a slow end."""
    rng, count = np.random.default_rng(seed), round(seconds * RATE)
    out, place = np.zeros(count + 2 * RATE), 0.1
    while place < seconds - 0.1:
        length = rng.uniform(0.2, 0.9)
        t, begin = np.arange(int(length * RATE)) / RATE, int(place * RATE)
        note = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) / k for f in 220 * 2 ** (rng.integers(0, 30, 2) / 12) for k in (1, 2, 3) for f in (f * k,))
        note = (note + rng.normal(size=len(t)) * np.exp(-60 * t)) * np.exp(-4 * t / length) * np.minimum(1, (length - t) * 100) * rng.uniform(0.03, 0.12)
        out[begin:begin + len(t)] += note
        place += rng.uniform(0.1, 0.5) + pause
    return out[:count].astype(np.float32)


def in_a_room(sound, seed=0):
    """What a phone at the other end of the room makes of it."""
    rng, n = np.random.default_rng(seed), RATE // 2
    echo = rng.normal(size=n) * 10 ** (-3 * np.arange(n) / n) * 0.03
    echo[0] = 1
    size = 1 << int(np.ceil(np.log2(len(sound) + n)))
    return (0.6 * np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(echo, size), size)[:len(sound)] + rng.normal(size=len(sound)) * 0.004).astype(np.float32)


def taken(film, start, seconds, speed=1.0):
    return np.interp(start * RATE + np.arange(round(seconds * RATE)) * speed, np.arange(len(film)), film, left=0, right=0).astype(np.float32)


def sound_file(path, sound, *more):
    subprocess.run([ffmpeg.tool("ffmpeg"), "-y", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-", *more, str(path)],
                   input=np.ascontiguousarray(sound, "<f4").tobytes(), check=True)
    return str(path)


def video_file(path, sound, tracks=1):
    raw = sound_file(path.with_suffix(".wav"), sound)
    ffmpeg.run(["-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=64x48:r=25:d={len(sound) / RATE}", "-i", raw, "-map", "0", *["-map", "1"] * tracks,
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "flac", str(path)])
    return str(path)


def heard(path, stream=0):
    out, _ = ffmpeg.run(["-v", "error", "-i", str(path), "-map", f"0:a:{stream}", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"], binary=True)
    return np.frombuffer(out, "<f4")


def likeness(a, b):
    """1 if two sounds are the same up to 2 kHz, where a tenth of a millisecond is already a difference."""
    size = min(len(a), len(b))
    a, b = (np.fft.irfft(np.fft.rfft(x[:size]) * (np.fft.rfftfreq(size, 1 / RATE) < 2000), size) for x in (a, b))
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12))


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    folder = tmp_path_factory.mktemp("film")
    sound = tune(90, 1)
    return sound, sound_file(folder / "film.m4a", sound, "-c:a", "aac", "-b:a", "192k"), folder


def test_lined_up_to_a_fraction_of_a_millisecond(film, tmp_path):
    sound, path, _folder = film
    info = ffmpeg.probe(video_file(tmp_path / "in.mkv", in_a_room(taken(sound, 20, 50, 1 + 80e-6))))
    track = soundtrack.find(info, path)
    [(start, end, at, speed)] = track.pieces
    assert (start, end) == (0, 50) and abs(at - 20) < 5e-4 and abs((at + 50 * speed) - (20 + 50 * (1 + 80e-6))) < 5e-4
    assert 0.2 < track.level < 5 and soundtrack.Soundtrack.parse(str(track)).pieces[0].at == pytest.approx(at, abs=1e-8)

    out = soundtrack.write(info, track, tmp_path / "new.flac", start=10.5, duration=20)
    new = heard(out.path)
    assert (len(new), out.duration, out.audio) == (20 * RATE, 20, ("flac",))
    assert likeness(new, taken(sound, 20 + 10.5 * (1 + 80e-6), 20, 1 + 80e-6)) > 0.98


def test_a_pause_and_an_early_start(film, tmp_path):
    """Filming began before the film did, and was stopped in between."""
    sound, path, _folder = film
    recorded = np.concatenate([taken(sound, -6, 30), taken(sound, 45, 30)])
    info = ffmpeg.probe(video_file(tmp_path / "in.mkv", in_a_room(recorded)))
    track = soundtrack.find(info, path)
    first, second = track.pieces
    assert first.start == pytest.approx(6, abs=0.001) and first.at < 0.001 and first.end == second.start == pytest.approx(30, abs=0.4)
    assert second.at - (second.start - 30) == pytest.approx(45, abs=0.001) and second.end == 60
    new = heard(soundtrack.write(info, track, tmp_path / "new.flac").path)
    assert len(new) == 60 * RATE
    for begin, end in ((7, 29), (31, 59)):
        assert likeness(new[begin * RATE:end * RATE], recorded[begin * RATE:end * RATE]) > 0.99
    assert np.sqrt(np.mean(new[:5 * RATE] ** 2)) > 0.001        # the video's own sound, before the film begins
    jumps = np.abs(np.diff(new))
    for place in (first.start, first.end):          # no click where one goes over into the other
        assert jumps[round((place - 0.03) * RATE):round((place + 0.03) * RATE)].max() <= np.percentile(jumps[7 * RATE:], 99.99)


def test_european_speed_and_a_short_video(film, tmp_path):
    sound, path, _folder = film
    fast = soundtrack.find(ffmpeg.probe(video_file(tmp_path / "fast.mkv", in_a_room(taken(sound, 10, 45, 25 / 24)))), path)
    assert len(fast.pieces) == 1 and fast.pieces[0].speed == pytest.approx(25 / 24, abs=5e-5) and fast.pieces[0].at == pytest.approx(10, abs=0.003)
    short = soundtrack.find(ffmpeg.probe(video_file(tmp_path / "short.mkv", in_a_room(taken(sound, 61, 8)))), path)
    assert [tuple(p) for p in short.pieces] == [(0, 8, pytest.approx(61, abs=0.001), pytest.approx(1, abs=1e-4))]


def test_the_right_language_is_chosen(film, tmp_path):
    sound, _path, _folder = film
    other = [sound_file(tmp_path / f"{i}.wav", s) for i, s in enumerate((tune(60, 9), sound[:60 * RATE]))]
    ffmpeg.run(["-v", "error", "-i", other[0], "-i", other[1], "-map", "0", "-map", "1", "-c:a", "flac", str(tmp_path / "both.mka")])
    track = soundtrack.find(ffmpeg.probe(video_file(tmp_path / "in.mkv", in_a_room(taken(sound, 5, 20)))), str(tmp_path / "both.mka"))
    assert track.stream == 1 and track.pieces[0].at == pytest.approx(5, abs=0.001)


def test_what_does_not_fit_is_refused(film, tmp_path):
    sound, path, _folder = film
    info = ffmpeg.probe(video_file(tmp_path / "in.mkv", in_a_room(tune(40, 77))))
    with pytest.raises(soundtrack.SoundError, match="same sound"):
        soundtrack.find(info, path)
    silent = tmp_path / "silent.mkv"
    ffmpeg.run(["-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=25:d=4", str(silent)])
    with pytest.raises(soundtrack.SoundError, match="nothing to compare"):
        soundtrack.find(ffmpeg.probe(str(silent)), path)
    with pytest.raises(soundtrack.SoundError, match="no sound"):
        soundtrack.find(info, str(silent))
    quiet = ffmpeg.probe(video_file(tmp_path / "quiet.mkv", np.zeros(10 * RATE, np.float32)))
    with pytest.raises(soundtrack.SoundError):
        soundtrack.find(quiet, path)
    for bad in ("x", "[]", '["a", 0, 1, []]', '["a", 0, 1, [[2, 1, 0, 1]]]', '["a", 0, 1, [[0, 1, 0, 9]]]'):
        with pytest.raises(SettingsError):
            Settings.parse({"sound": bad})


@pytest.fixture
def swapped(film, tmp_path):
    sound, path, _folder = film
    clip = video_file(tmp_path / "in.mkv", in_a_room(taken(sound, 30, 12)), tracks=2)
    return sound, clip, str(soundtrack.Soundtrack(path, 0, (soundtrack.Piece(0, 12, 30, 1),)))


def test_exports_get_the_new_sound(swapped, tmp_path):
    sound, clip, chosen = swapped
    out = process(clip, tmp_path / "cut.mkv", Settings.parse(EXACT | {"sound": chosen, "start": 2.0, "end": 9.0}))
    assert likeness(heard(out), sound[32 * RATE:39 * RATE]) > 0.99 > 0.95 > likeness(heard(out, 1), sound[32 * RATE:39 * RATE])
    assert abs(len(heard(out)) - 7 * RATE) < RATE // 100
    out = process(clip, tmp_path / "louder.mkv", Settings.parse(EXACT | {"sound": chosen, "level": 0.5}))
    assert likeness(heard(out), sound[30 * RATE:42 * RATE]) > 0.5 and len(heard(out)) == pytest.approx(12 * RATE, abs=RATE // 100)
    # Parts that are left out and moved together.
    parts = json.dumps([[1, 3, {}], [6, 8, {}]])
    out = process(clip, tmp_path / "parts.mkv", Settings.parse(EXACT | {"sound": chosen, "parts": parts}))
    right = np.concatenate([sound[31 * RATE:33 * RATE], sound[36 * RATE:38 * RATE]])
    assert likeness(heard(out), right) > 0.99 > 0.95 > likeness(heard(out, 1), right)
    # Joined with a video that keeps its own.
    joined = process([edit.Clip(clip, Settings.parse(EXACT | {"sound": chosen, "end": 3.0})), edit.Clip(clip, Settings.parse(EXACT | {"end": 2.0}))], tmp_path / "joined.mkv")
    assert likeness(heard(joined)[:3 * RATE], sound[30 * RATE:33 * RATE]) > 0.99
    assert likeness(heard(joined)[3 * RATE:], heard(clip)[:2 * RATE]) > 0.99
    assert {p.suffix for p in tmp_path.iterdir()} <= {".mkv", ".wav"}
    gone = dataclasses.replace(soundtrack.Soundtrack.parse(chosen), path=str(tmp_path / "gone.m4a"))
    with pytest.raises(ffmpeg.FFmpegError, match="gone"):
        process(clip, tmp_path / "no.mkv", Settings.parse(EXACT | {"sound": str(gone)}))


def test_in_the_window(call, film, swapped):  # noqa: F811
    sound, clip, _chosen = swapped
    media = call("/api/open", {"path": clip})[1]

    def done(answer):
        id_ = answer[1]["id"]
        return wait(lambda: (v := call(f"/api/preview/{id_}")[1])["state"] != "running" and v), id_

    found, _id = done(call("/api/sound", {"id": media["id"], "path": film[1]}))
    assert found["state"] == "done" and found["found"]["name"] == "film.m4a" and found["found"]["covers"] == pytest.approx(12, abs=0.1)
    settings = SETTINGS | EXACT | {"sound": found["found"]["sound"]}
    listened, id_ = done(call("/api/preview", {"id": media["id"], "settings": settings, "time": 4, "seconds": 5, "sound": True}))
    assert listened["state"] == "done"
    for name, right in (("before", heard(clip)[4 * RATE:9 * RATE]), ("after", sound[34 * RATE:39 * RATE])):
        (film[2] / name).write_bytes(call(f"/api/preview/{id_}/{name}")[1])
        assert likeness(heard(film[2] / name), right) > 0.99
    refused, _id = done(call("/api/sound", {"id": media["id"], "path": clip.replace("in.mkv", "in.wav")}))
    assert refused["state"] == "done"       # the same recording fits as well
    assert call("/api/sound", {"id": media["id"], "path": "/no/such/file"})[0] == 400


def test_on_the_command_line(film, swapped, tmp_path, capsys):
    out = tmp_path / "out.mkv"
    assert cli.main(["run", swapped[1], "-o", str(out), "--model", "none", "--size", "1x", "--codec", "ffv1", "--sound", film[1]]) == 0
    assert "fits 12 of 12 s" in capsys.readouterr().out and likeness(heard(out), swapped[0][30 * RATE:42 * RATE]) > 0.99
