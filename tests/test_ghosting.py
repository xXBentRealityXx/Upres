import json

import cv2
import numpy as np
import pytest

from upres import analyze, ffmpeg, ghosting, pipeline
from upres.pipeline import Settings, process


def scene(count, speed=9.0, seed=0, size=(240, 426)):
    """Two layers of blobs and edges that move apart, with noise as cameras have it."""
    rng = np.random.default_rng(seed)
    height, width = size
    big = [cv2.resize(rng.random((h, w, 3)).astype(np.float32), (width * 3, height), interpolation=cv2.INTER_NEAREST) for h, w in ((16, 84), (10, 50))]
    mask = cv2.resize((rng.random((6, 40)) > 0.6).astype(np.float32), (width * 3, height), interpolation=cv2.INTER_NEAREST)
    out = []
    for i in range(count):
        move = lambda p, v: cv2.warpAffine(p, np.float32([[1, 0, -v * i - 20], [0, 1, 0]]), (width, height), flags=cv2.INTER_LINEAR)  # noqa: E731
        cover = move(mask, speed)[..., None]
        picture = 0.15 + 0.7 * (cover * move(big[0], speed) + (1 - cover) * move(big[1], speed * 0.4))
        out.append(cv2.GaussianBlur(picture, (0, 0), 0.8))
    return out


def noisy(frames, dtype=np.uint8):
    rng, peak = np.random.default_rng(1), np.iinfo(dtype).max
    return [np.clip((f + rng.normal(0, 0.008, f.shape)) * peak + 0.5, 0, peak).astype(dtype) for f in frames]


def trail(frames, share):
    out = [frames[0]]
    for frame in frames[1:]:
        out.append((1 - share) * frame + share * out[-1])
    return out


def converted(frames, linear=False, roll=0.0):
    """24 to 30 frames per second by mixing, or as a camera sees it: in light, and from top to bottom."""
    to, back = (lambda f: f ** 2.2, lambda f: f ** (1 / 2.2)) if linear else (lambda f: f, lambda f: f)
    out, height = [], len(frames[0])
    for i in range(int(len(frames) * 1.25) - 3):
        begin = 0.3 + i * 0.8 + roll * (np.arange(height) / height)[:, None, None]
        first = np.floor(begin.min()).astype(int)
        weights = [np.clip(np.minimum(begin + 0.8, k + 1) - np.maximum(begin, k), 0, None) / 0.8 for k in range(first, first + 3)]
        out.append(back(sum(w * to(frames[k]) for w, k in zip(weights, range(first, first + 3)))).astype(np.float32))
    return out


def clean(frames):
    remover = ghosting.Ghosting(True)
    try:
        return [out for f in frames for out in remover.push(f)] + remover.flush(), list(remover.shares)
    finally:
        remover.close()


def error(made, truth):
    peak = np.iinfo(made[0].dtype).max
    return float(np.mean([np.abs(a / peak - b).mean() for a, b in zip(made[2:], truth[2:])])) * 255


def test_clean_video_stays_as_it_is():
    for speed in (0.0, 0.4, 1.5, 4.0, 9.0):
        frames = noisy(scene(10, speed))
        made, _ = clean(frames)
        assert len(made) == 10 and all(np.array_equal(a, b) for a, b in zip(made, frames)), speed


@pytest.mark.parametrize("share, dtype", [(0.15, np.uint8), (0.3, np.uint16), (0.5, np.uint8)])
def test_trails(share, dtype):
    truth = scene(12)
    seen = noisy(trail(truth, share), dtype)
    made, shares = clean(seen)
    assert made[0].dtype == dtype
    assert all(abs(s.amount - share) < 0.03 for s in shares[1:])
    assert error(made, truth) < 0.5 * error(seen, truth)


def test_double_images_from_another_frame_rate():
    truth = scene(20)
    seen = noisy(converted(truth))
    made, shares = clean(seen)
    amounts = [s.amount for s in shares[1:-1]]
    assert sum(a > 0.06 for a in amounts) >= 0.6 * len(amounts)
    nearest = lambda frames: np.mean([min(np.abs(f / 255 - t).mean() for t in truth) for f in frames[2:-1]])  # noqa: E731
    assert nearest(made) < 0.5 * nearest(seen)


def test_a_camera_that_films_a_screen():
    truth = scene(20)
    seen = noisy(converted(truth, linear=True, roll=0.4))
    made, shares = clean(seen)
    assert sum(abs(s.slope) > 0.2 for s in shares) >= 4
    # Each row may come from the frame before or after.
    rows = lambda f: np.min([np.abs(f / 255 - t).mean((1, 2)) for t in truth], axis=0).mean()  # noqa: E731
    assert np.mean([rows(f) for f in made[2:-1]]) < 0.75 * np.mean([rows(f) for f in seen[2:-1]])


def test_nothing_crosses_a_cut_and_repeats_stay_repeats():
    a, b = trail(scene(8), 0.35), trail(scene(8, seed=5), 0.35)
    frames = noisy([f for f in a for _ in range(2)][:14] + b)
    frames[1:14:2] = frames[0:14:2]
    made, _ = clean(frames)
    assert np.array_equal(made[14], frames[14])       # the first one of a scene has nothing before it
    assert all(np.array_equal(made[i], made[i + 1]) for i in range(4, 14, 2))
    assert not np.array_equal(made[8], frames[8])


@pytest.fixture
def film(tmp_path):
    def build(name, frames):
        import subprocess
        height, width = frames[0].shape[:2]
        path = tmp_path / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "25", "-i", "-",
                        "-pix_fmt", "yuv444p", "-c:v", "ffv1", str(path)], input=np.stack(frames).tobytes(), check=True)
        return str(path)
    return build


def test_exports_previews_and_suggestions(film, decode, tmp_path):
    truth = scene(30, 5.0)
    ghosted, plain = film("ghosted.mkv", noisy(trail(truth, 0.4))), film("plain.mkv", noisy(truth))
    settings = {"model": "none", "size": "1x", "codec": "ffv1", "hardware": False, "deinterlace": "off", "ghosting": True}
    made = decode(process(ghosted, tmp_path / "made.mkv", Settings.parse(settings)))
    assert len(made) == 30 and error(made, truth) < 0.5 * error(decode(ghosted), truth)
    with_, without = (decode(process(plain, tmp_path / f"{on}.mkv", Settings.parse(settings | {"ghosting": on}))) for on in (True, False))
    assert np.array_equal(np.stack(with_), np.stack(without))
    info = ffmpeg.probe(ghosted)
    _, after = pipeline.preview_frame(info, 20 / 25, Settings.parse(settings))
    assert np.abs(after.astype(float) - made[20]).mean() < 1
    found = analyze.analyze(info)
    assert found["settings"]["ghosting"] and "Ghosting" in found["findings"]
    assert not analyze.analyze(ffmpeg.probe(plain))["settings"]["ghosting"]
    parts = json.dumps([[0, 0.4, {}], [0.4, 1.2, {"ghosting": False}]])
    mixed = decode(process(ghosted, tmp_path / "parts.mkv", Settings.parse(settings | {"parts": parts})))
    changed = [np.abs(mixed[i].astype(int) - decode(ghosted)[i]).max() for i in (5, 20)]
    assert changed[0] > 20 and changed[1] <= 3
