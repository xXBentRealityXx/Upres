"""Dust, dropouts and scratches."""

import cv2
import numpy as np
import pytest

from upres import film, pipeline
from upres.film import FilmRepair

W, H = 480, 320


def texture(seed=0):
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.integers(40, 200, (18, 26, 3), np.uint8), (W + 200, H + 100), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0, 40, (H + 100, W + 200, 1)).astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(coarse + fine, 20, 220).astype(np.uint8)


def pan(count, speed=3, seed=0):
    """A camera moving over a still scene."""
    whole = texture(seed)
    return [whole[20:20 + H, 10 + i * speed:10 + i * speed + W].copy() for i in range(count)]


def run(frames, dust=0.6, scratches=0.0):
    repair, out = FilmRepair(dust, scratches), []
    for frame in frames:
        out += repair.push(frame)
    out += repair.flush()
    repair.close()
    assert len(out) == len(frames)
    return out


def apart(a, b, box=None):
    difference = np.abs(a.astype(int) - b).max(axis=2)
    return difference[box] if box else difference


SPECKS = ((100, 80, 250), (300, 200, 15), (400, 60, 245))


def dirty(frame, number):
    frame = frame.copy()
    for x, y, color in SPECKS:
        cv2.circle(frame, ((x + number * 37) % (W - 20) + 10, (y + number * 53) % (H - 20) + 10), 3, (color,) * 3, -1, cv2.LINE_AA)
    cv2.line(frame, (60, 30 + number * 29 % 250), (260, 30 + number * 29 % 250), (240,) * 3, 1)     # a dropout
    return frame


@pytest.mark.parametrize("deep", [False, True])
def test_dust_and_dropouts_go(deep):
    clean = pan(10)
    soiled = [dirty(f, i) for i, f in enumerate(clean)]
    if deep:
        clean, soiled = ([f.astype(np.uint16) * 257 for f in fs] for fs in (clean, soiled))
    before = sum(apart(a, b).sum() for a, b in zip(soiled, clean))
    after = sum(apart(a, b).sum() for a, b in zip(run(soiled), clean))
    assert after < 0.15 * before


def test_clean_video_is_left_alone():
    frames = pan(10, speed=7)
    assert np.mean([(apart(a, b) > 8).mean() for a, b in zip(run(frames, 1.0), frames)]) < 1e-4


@pytest.mark.parametrize("speed", [3, 9, 15])
def test_a_small_ball_is_not_dust(speed):
    clean, frames = pan(14, speed=2), []
    for i, frame in enumerate(clean):
        frame = frame.copy()
        cv2.circle(frame, (60 + i * speed, 100 + i * 2), 4, (250, 250, 250), -1, cv2.LINE_AA)
        frames.append(frame)
    out = run(frames, 0.6)
    lost = [apart(out[i], frames[i], (slice(94 + i * 2, 107 + i * 2), slice(54 + i * speed, 67 + i * speed))).max() > 60 for i in range(1, 13)]
    assert sum(lost) <= 1


def test_film_frames_that_are_shown_twice():
    clean = [f for f in pan(7, speed=4) for _ in (0, 1)]
    soiled = [dirty(f, i // 2) for i, f in enumerate(clean)]   # so is their dust
    before = sum(apart(a, b).sum() for a, b in zip(soiled, clean))
    assert sum(apart(a, b).sum() for a, b in zip(run(soiled), clean)) < 0.25 * before


def test_cuts_and_flashes():
    a, b = pan(6, seed=1), pan(6, seed=2)
    frames = a + b
    out = run(frames, 1.0)
    assert max((apart(x, y) > 8).mean() for x, y in zip(out, frames)) < 1e-3
    a[3] = cv2.add(a[3], (60, 60, 60, 0))      # a flash is not damage
    assert (apart(run(a, 1.0)[3], a[3]) > 8).mean() < 1e-3


def test_flickering_light_does_not_hide_dust():
    clean = [np.clip(f * (1 + 0.06 * (-1) ** i), 0, 255).astype(np.uint8) for i, f in enumerate(pan(10))]
    soiled = [dirty(f, i) for i, f in enumerate(clean)]
    before = sum(apart(a, b).sum() for a, b in zip(soiled, clean))
    assert sum(apart(a, b).sum() for a, b in zip(run(soiled), clean)) < 0.25 * before


def test_scratches_go_and_upright_things_stay():
    clean = pan(4)
    for i, frame in enumerate(clean):
        frame[:200, 150 - i * 3:153 - i * 3] = 30         # a post, which does not reach the bottom
        frame[:, 400:430] = 60                            # a wide door
    soiled = []
    for frame in clean:
        frame = frame.astype(np.float32)
        frame[:, 249:251] = frame[:, 249:251] * 0.4 + 235 * 0.6
        frame[:, 80:81] = frame[:, 80:81] * 0.3
        soiled.append(frame.astype(np.uint8))
    before = sum(apart(a, b).sum() for a, b in zip(soiled, clean))
    out = run(soiled, 0, 0.6)
    assert sum(apart(a, b).sum() for a, b in zip(out, clean)) < 0.4 * before
    assert all(np.array_equal(a, b) for a, b in zip(run(clean, 0, 1.0), clean))


@pytest.mark.parametrize("count", [0, 1, 2, 5])
def test_very_short_videos(count):
    frames = pan(count)
    assert all((apart(a, b) > 8).mean() < 1e-3 for a, b in zip(run(frames, 1.0, 1.0), frames))


def test_tiny_and_flat_pictures():
    for shape in ((16, 16, 3), (40, 700, 3)):
        frames = [np.full(shape, 90, np.uint8) for _ in range(6)]
        assert all(np.array_equal(a, b) for a, b in zip(run(frames, 1.0, 1.0), frames))


def test_in_an_export_and_a_preview(make, tmp_path, decode):
    path = str(tmp_path / "in.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (W, H))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write video here")
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 98)
    clean = pan(12)
    for i, frame in enumerate(clean):
        writer.write(cv2.cvtColor(dirty(frame, i), cv2.COLOR_RGB2BGR))
    writer.release()
    settings = pipeline.Settings.parse({"model": "none", "size": "1x", "codec": "ffv1", "dust": 0.6, "deinterlace": "off"})
    out = decode(pipeline.process(path, tmp_path / "o.mkv", settings))
    untouched = decode(path)
    assert len(out) == len(untouched) == 12
    dirt = [apart(dirty(f, i), f) > 60 for i, f in enumerate(clean)]
    left = lambda pictures: np.mean([apart(p, c)[d].mean() for p, c, d in zip(pictures, clean, dirt)])  # noqa: E731
    assert left(out) < 0.3 * left(untouched)
    from upres import ffmpeg
    before, after = pipeline.preview_frame(ffmpeg.probe(path), 5.5 / 25, settings)
    assert apart(after, clean[5])[dirt[5]].mean() < 0.4 * apart(before, clean[5])[dirt[5]].mean()


def test_specks_over_the_limit_do_not_take_forever():
    rng = np.random.default_rng(1)
    frames = pan(5)
    for frame in frames:
        frame[rng.integers(0, H, 900), rng.integers(0, W, 900)] = 250
    run(frames, 1.0)
    assert film.MOST_SPOTS <= 500
