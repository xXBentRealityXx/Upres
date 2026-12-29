import json

import cv2
import numpy as np
import pytest

from upres import analyze, ffmpeg, ghosting, pipeline, rhythm, smear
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


def clean(frames, fps=0):
    remover = ghosting.Ghosting(True, fps)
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


# --- the rhythm of a film on a screen ---

def filmed(films, truth=rhythm.Rhythm(True, 0.7992, 0.37, 0.9, 0.5), blur=0):
    """What a camera sees, and the frames it should have seen."""
    height, out, best = len(films[0]), [], []
    heights = (np.arange(height) + 0.5) / height - 0.5
    for number in range(int((len(films) - 4) / truth.rate)):
        begin = truth.phase + number * truth.rate
        base = 2 * int(np.floor((begin - truth.rate) / 2))
        shares = rhythm.Rhythm(truth.pulldown, truth.rate, begin - base, truth.exposure, truth.roll).shares(np.array([0]), heights)[:, 0]
        # ``shares`` counts from an even film frame at or before the first one that it needs.
        base += 2 * int(np.floor((begin - base - truth.rate * abs(truth.roll) / 2) / 2))
        seen = [(shares[:, k], films[max(0, base + k)]) for k in range(shares.shape[1]) if shares[:, k].any()]
        out.append((sum(w[:, None, None] * f ** 2.2 for w, f in seen) ** (1 / 2.2)).astype(np.float32))
        best.append(max(seen, key=lambda s: s[0].mean())[1])
    return out, best


def quick_shots(count=80):
    """Fast motion that blurs, and a cut after every 10 frames."""
    out = []
    for seed in range(count // 10):
        frames = scene(40, 12, seed, (160, 284))
        out += [np.mean(frames[4 * i:4 * i + 3], axis=0) for i in range(10)]
    return out


def test_the_rhythm_is_found():
    truth = rhythm.Rhythm(True, 0.7992, 0.37, 0.9, 0.5)
    seen = noisy(filmed(quick_shots(), truth)[0])
    finder = rhythm.Finder(29.97)
    for number, frame in enumerate(seen[:40]):
        finder.push(number, finder.small(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255))
    found = finder.look()
    assert found.pulldown and found.linear and abs(found.exposure - 0.9) < 0.08 and abs(found.roll - 0.5) < 0.08
    middle = [(r.phase + 25 * r.rate + r.rate * r.exposure / 2) % 2 for r in (found, truth)]
    assert abs((middle[0] - middle[1] + 1) % 2 - 1) < 0.06


def test_a_film_with_quick_shots():
    seen, truth = filmed(quick_shots())
    frames = noisy(seen)
    # Where the end of one scene is mixed with the start of the next, too.
    alone, with_rhythm = clean(frames)[0], clean(frames, 29.97)[0]
    assert len(with_rhythm) == len(frames)
    assert error(with_rhythm, truth) < 0.45 * error(alone, truth) and error(with_rhythm, truth) < 0.3 * error(frames, truth)


def test_dropped_frames_shift_the_rhythm():
    seen, truth = filmed(quick_shots())
    keep = [i for i in range(len(seen)) if i not in (45, 46)]
    frames, truth = noisy([seen[i] for i in keep]), [truth[i] for i in keep]
    made = clean(frames, 30)[0]
    assert error(made[60:], truth[60:]) < 0.35 * error(frames[60:], truth[60:])
    assert error(made[36:56], truth[36:56]) < error(frames[36:56], truth[36:56])


@pytest.mark.parametrize("fps", [24, 25, 29.97, 50, 60])
def test_ordinary_video_has_no_rhythm(fps):
    finder = rhythm.Finder(fps)
    assert finder.active == (fps not in (24, 25))
    for speed in (0.5, 3, 12) if finder.active else ():
        finder = rhythm.Finder(fps)
        for number, frame in enumerate(noisy(scene(45, speed, 3, (160, 284)))):
            finder.push(number, finder.small(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255))
            assert number % 5 or finder.look() is None


def blended(frames, strength=0.45, limit=25):
    """As phones do it: where little changes, part of the finished frame before stays."""
    out = [frames[0].astype(np.float32)]
    for frame in frames[1:]:
        gap = cv2.GaussianBlur(np.abs((frame - out[-1]) @ np.float32([0.299, 0.587, 0.114])), (0, 0), 2.7)
        kept = (strength * np.exp(-(gap / limit) ** 2))[..., None]
        out.append(frame * (1 - kept) + out[-1] * kept)
    return [np.uint8(f + 0.5) for f in out]


def learned(frames):
    finder = rhythm.Finder(30)
    for i, frame in enumerate(frames):
        finder.push(i, finder.small(ghosting._light(frame)))
        if i % 5 == 4:
            finder.look()
    return finder


def test_the_blending_of_the_camera_is_found_and_undone():
    films = [cv2.resize(f * 0.35 + 0.25, (568, 320)) for f in quick_shots(60)]        # little contrast, where phones blend the most
    plain = noisy(filmed(films)[0])
    seen = blended([f.astype(np.float32) for f in plain])
    found = learned(seen).smear
    assert found                    # rather too little than too much, as noise hides the rest
    assert learned(plain).smear is None
    undone = [seen[0]] + [smear.Smear(0.45, 25 / 255).undo(now, before) for before, now in zip(seen, seen[1:])]
    gap = lambda a: np.mean([np.abs(x.astype(float) - y).mean() for x, y in zip(a[5:], plain[5:])])  # noqa: E731
    assert undone[1].dtype == np.uint8 and gap(undone) < 0.6 * gap(seen)


def test_the_blending_is_found_although_the_camera_shakes_and_changes_its_exposure():
    films = [f * 0.35 + 0.25 for f in quick_shots(170)]
    ways = [filmed(films, rhythm.Rhythm(True, 0.7992, 0.37, exposure, 0.5))[0] for exposure in (0.95, 0.5, 0.75)]
    rng, place, seen = np.random.default_rng(4), np.zeros(2), []
    for i in range(len(ways[0])):
        place = 0.9 * place + rng.normal(0, 0.4, 2)
        frame = cv2.resize(ways[i // 25 % 3][i], (568, 320))
        seen.append(cv2.warpAffine(frame, np.float32([[1, 0, place[0]], [0, 1, place[1]]]), (568, 320), borderMode=cv2.BORDER_REPLICATE))
    plain = noisy(seen)
    found = learned(blended([f.astype(np.float32) for f in plain]))
    assert found.smear and np.mean(found._smears._sides) < -0.1
    clean = learned(plain)
    assert clean.smear is None and np.mean(clean._smears._sides) > -0.05


def test_the_exposure_may_change():
    films = quick_shots()
    long, short = (filmed(films, rhythm.Rhythm(True, 0.7992, 0.37, exposure, 0.5))[0] for exposure in (0.9, 0.4))
    finder = learned(noisy(long[:40] + short[40:58]))
    near = finder.check(finder._found, 50)[0]
    assert finder._found.exposure > 0.75 and abs(near.exposure - 0.4) < 0.2
