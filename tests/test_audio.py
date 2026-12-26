"""Sound repair."""

import json

import numpy as np
import pytest

from upres import audio, ffmpeg
from upres.analyze import analyze
from upres.pipeline import Settings, process

RATE = audio.RATE
NONE = {"model": "none", "size": "1x", "codec": "h264", "quality": "smaller", "hardware": False}
rng = np.random.default_rng(1)
time = np.arange(8 * RATE) / RATE


def bursts():
    """Half-second chirps with half-second pauses."""
    return (0.2 * np.sin(2 * np.pi * (400 + 200 * np.sin(5 * time)) * time) * (time % 1 < 0.5)).astype(np.float32)


def hum(mains, amount=0.02):
    return sum(amount / k * np.sin(2 * np.pi * mains * k * time + k) for k in (1, 2, 3, 5)).astype(np.float32)


def level(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)


@pytest.fixture
def film(tmp_path):
    def build(*tracks, name="in.mkv", codec="pcm_s16le"):
        args = ["-f", "lavfi", "-i", "color=gray:s=160x120:r=25:d=8"]
        for i, track in enumerate(tracks):
            raw = tmp_path / f"{i}.raw"
            np.ascontiguousarray(track, "<f4").tofile(raw)
            args += ["-f", "f32le", "-ar", str(RATE), "-ac", str(1 if track.ndim == 1 else track.shape[1]), "-i", str(raw)]
        maps = [a for i in range(len(tracks) + 1) for a in ("-map", str(i))]
        ffmpeg.run(["-v", "error", "-y", *args, *maps, "-c:v", "libx264", "-c:a", codec, str(tmp_path / name)])
        return ffmpeg.probe(str(tmp_path / name))

    return build


def sound(path, track=0):
    raw, _ = ffmpeg.run(["-v", "error", "-i", str(path), "-map", f"0:a:{track}", "-ac", "1", "-ar", str(RATE),
                         "-f", "f32le", "-"], binary=True)
    return np.frombuffer(raw, "<f4")


@pytest.mark.parametrize("mains", [50, 60])
def test_hum_is_found_and_removed(film, tmp_path, mains):
    info = film(bursts() + hum(mains))
    assert audio.measure(info)["hum"]
    out = sound(process(info, tmp_path / "o.mkv", Settings(hum=True, **NONE)))
    pause = (time % 1 > 0.65) & (time % 1 < 0.9) & (time > 2)
    assert level(out[:len(time)][pause]) < level(hum(mains)) - 12
    assert abs(level(out[:len(time)][~pause & (time % 1 < 0.5)]) - level(bursts()[time % 1 < 0.5])) < 1


def test_music_is_not_mistaken_for_hum():
    notes = [55, 110, 100, 165, 150, 220, 200, 247]     # bass notes near overtones of the mains
    tune = sum(np.where((time * 4).astype(int) % 8 == i, np.sin(2 * np.pi * n * time), 0) for i, n in enumerate(notes))
    assert audio.find_hum([(0.3 * tune)[::12]], 4000) == []
    assert audio.find_hum([(0.01 * rng.standard_normal(len(time)))[::12]], 4000) == []


@pytest.mark.parametrize("block", [777, 50000])
@pytest.mark.parametrize("channels", [1, 2])
def test_noise_reducer_keeps_length_and_timing(block, channels):
    clean = np.stack([bursts()] * channels, axis=1)
    noisy = clean + rng.normal(0, 0.01, clean.shape).astype(np.float32)
    reducer = audio.NoiseReducer(audio.noise_profile([noisy[:, 0]]), 0.6, channels)
    out = np.concatenate([reducer.push(noisy[i:i + block]) for i in range(0, len(noisy), block)] + [reducer.flush()])
    assert out.shape == clean.shape
    assert np.mean((out - clean) ** 2) < 0.3 * np.mean((noisy - clean) ** 2)
    pause = time % 1 > 0.6
    assert level(out[pause]) < level(noisy[pause]) - 12


def test_noise_reducer_is_transparent_without_noise():
    clean = bursts()[:, None] + rng.normal(0, 1e-5, (len(time), 1)).astype(np.float32)
    reducer = audio.NoiseReducer(audio.noise_profile([clean[:, 0]]), 1, 1)
    out = np.concatenate([reducer.push(clean), reducer.flush()])
    assert level(out - clean) < level(clean) - 45


@pytest.mark.parametrize("size", [0, 1, 500, 3000])
def test_very_short_sounds(size):
    reducer = audio.NoiseReducer(np.ones(1025, np.float32), 0.5, 1)
    data = np.zeros((size, 1), np.float32)
    assert len(np.concatenate([reducer.push(data), reducer.flush()])) == size


def in_a_room(sound, seconds=0.6):
    """The sound as heard across a room, and with only the first 50 ms of its echo."""
    t = np.arange(int(seconds * RATE)) / RATE
    echo = rng.standard_normal(len(t)) * 10 ** (-3 * t / seconds) * (t > 0.005)
    echo *= 1.2 / np.sqrt(np.sum(echo ** 2))
    echo[0] = 1
    size = 2 * len(sound)
    heard = lambda e: np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(e, size), size)[:len(sound)]  # noqa: E731
    return heard(echo).astype(np.float32), heard(echo * (t < 0.05)).astype(np.float32)


@pytest.mark.parametrize("block", [30000, 700000])
def test_echo_is_reduced_without_shifting_the_sound(block):
    far = np.stack([in_a_room(np.tile(bursts(), 3))[0]] * 2, axis=1)       # 24 s, so pieces have to join up
    reducer = audio.EchoReducer(0.6, 2)
    out = np.concatenate([reducer.push(far[i:i + block]) for i in range(0, len(far), block)] + [reducer.flush()])
    assert out.shape == far.shape
    at = np.arange(len(far)) / RATE
    pause, sounding = (at % 1 > 0.65) & (at % 1 < 0.9), at % 1 < 0.5
    assert level(out[pause]) - level(out[sounding]) < level(far[pause]) - level(far[sounding]) - 4
    assert abs(level(out[sounding]) - level(far[sounding])) < 4
    seam = slice(int(9.2 * RATE), int(10.2 * RATE))                         # where the second piece takes over
    step = np.abs(np.diff(out[:, 0]))
    assert step[seam].max() < 1.5 * step.max()
    shift = np.fft.irfft(np.fft.rfft(out[:, 0]) * np.fft.rfft(far[:, 0]).conj())
    late = np.argmax(shift) % len(time)                                     # the sound repeats itself that often
    assert min(late, len(time) - late) <= 2


@pytest.mark.parametrize("size", [1, 5000, 60000])
def test_echo_reducer_handles_short_sounds(size):
    reducer = audio.EchoReducer(1.0, 1)
    data = np.zeros((size, 1), np.float32)
    assert len(np.concatenate([reducer.push(data), reducer.flush()])) == size


def test_repaired_sound_stays_in_sync_after_trimming(film, tmp_path):
    clicks = bursts() + rng.normal(0, 0.003, len(time)).astype(np.float32)
    settings = Settings(hiss=0.5, level=0.3, hum=True, echo=0.4, start=1.4, end=6, **NONE)
    out = sound(process(film(clicks), tmp_path / "o.mkv", settings))
    assert abs(len(out) - 4.6 * RATE) < 0.05 * RATE
    want = np.abs(bursts()[int(1.4 * RATE):])[:len(out)]
    shifts = range(-2400, 2401, 48)
    best = max(shifts, key=lambda s: float(np.dot(np.roll(np.abs(out[:len(want)]), s), want)))
    assert abs(best) <= 96       # 2 ms


def test_every_track_is_repaired_and_kept(film, tmp_path):
    stereo = np.stack([bursts(), bursts() * 0.5], axis=1)
    info = film(bursts() + hum(50), stereo + hum(50)[:, None])
    out = process(info, tmp_path / "o.mp4", Settings(hum=True, **NONE))
    streams = json.loads(ffmpeg.run(["-v", "error", "-show_streams", "-of", "json", str(out)], tool_name="ffprobe")[0])
    tracks = [s for s in streams["streams"] if s["codec_type"] == "audio"]
    assert [t["channels"] for t in tracks] == [1, 2] and {t["codec_name"] for t in tracks} == {"aac"}


def test_untouched_sound_is_copied(film, tmp_path):
    info = film(bursts(), name="in.mp4", codec="aac")
    out = process(info, tmp_path / "o.mp4", Settings(**NONE))
    assert np.array_equal(sound(out), sound(info.path))


def test_level_raises_quiet_parts(film, tmp_path):
    uneven = np.concatenate([bursts(), bursts() * 0.1])
    audio.clean(film(uneven), 0, audio.Repair(level=1.0), tmp_path / "o.flac")
    out = sound(tmp_path / "o.flac")
    difference = lambda x: level(x[RATE:5 * RATE]) - level(x[11 * RATE:15 * RATE])  # noqa: E731
    assert difference(out) < difference(uneven) - 8
    assert np.abs(out).max() <= 1.0


def test_suggestions_cover_sound(film):
    result = analyze(film(bursts() + hum(60) + rng.normal(0, 0.008, len(time)).astype(np.float32)))
    assert {"Mains hum", "Audio hiss"} <= set(result["findings"])
    assert result["settings"]["hum"] is True and result["settings"]["hiss"] > 0
    result = analyze(film(bursts(), name="clean.mkv"))
    assert not {"Mains hum", "Audio hiss"} & set(result["findings"])
    assert result["settings"]["hum"] is False and result["settings"]["hiss"] == 0
