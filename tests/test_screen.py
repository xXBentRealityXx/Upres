"""Video filmed off a projector screen."""

import dataclasses
import subprocess

import cv2
import numpy as np
import pytest

from upres import ffmpeg, screen, screenlight
from upres.analyze import analyze
from upres.pipeline import Settings, SettingsError, output_size, preview_frame, process

FAST = {"model": "none", "size": "1x", "codec": "h264", "quality": "high", "hardware": False}
W, H = 640, 360
CORNERS = np.array([[0.20, 0.18], [0.82, 0.12], [0.84, 0.86], [0.17, 0.80]])


def movie(count, seed=1):
    """A picture with shapes in it that slides slowly, as film cameras do."""
    noise = np.random.default_rng(seed).integers(0, 256, (260, 640, 3), np.uint8)
    base = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 7), None, 70, 235, cv2.NORM_MINMAX)
    return [np.ascontiguousarray(base[10:235, 20 + 2 * i:420 + 2 * i]) for i in range(count)]


def filmed(frames, places, bands=0.0, vertical=False):
    out = []
    for i, (frame, corners) in enumerate(zip(frames, places)):
        source = np.float32([[0, 0], [400, 0], [400, 225], [0, 225]]) - 0.5
        matrix = cv2.getPerspectiveTransform(source, np.float32(corners * (W, H)) - 0.5)
        picture = cv2.warpPerspective(frame, matrix, (W, H), flags=cv2.INTER_LINEAR, borderValue=(9, 9, 9)).astype(float)
        length = W if vertical else H
        gain = 1 + bands * np.sin(2 * np.pi * (2.2 * np.arange(length) / length + 0.21 * i))
        picture *= gain[None, :, None] if vertical else gain[:, None, None]
        picture += np.random.default_rng(i).normal(0, 2, picture.shape)
        out.append(picture.clip(0, 255).astype(np.uint8))
    return out


@pytest.fixture
def save(tmp_path):
    def build(frames, name="film.mkv"):
        height, width = frames[0].shape[:2]
        subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                        f"{width}x{height}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv444p",
                        "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", str(tmp_path / name)],
                       input=b"".join(map(bytes, frames)), check=True)
        return ffmpeg.probe(str(tmp_path / name))

    return build


def walk(count, size=4.0):
    steps = np.cumsum(np.random.default_rng(3).normal(0, size, (count, 2)), axis=0)
    return CORNERS + (steps / (W, H))[:, None]


def pixels(difference):
    return np.abs(difference * (W, H)).max()


def test_screen_is_found(save):
    info = save(filmed(movie(12), [CORNERS] * 12))
    marks = screen.find(info, 0.2)
    assert pixels(marks.corners - CORNERS) < 2.5
    assert marks.time == pytest.approx(0.2)


def test_nothing_is_found_without_a_screen(save):
    dark = [np.full((H, W, 3), 12, np.uint8)] * 12
    assert screen.find(save(dark), 0.1) is None


def test_a_dark_scene_is_found_from_brighter_ones(save):
    frames = movie(40)
    frames[:8] = [f // 30 for f in frames[:8]]
    marks = screen.find(save(filmed(frames, [CORNERS] * 40)), 0.0)
    assert marks is not None and pixels(marks.corners - CORNERS) < 3


@pytest.mark.parametrize("shape", [4 / 3, 16 / 9, 2.39])
def test_true_proportions_are_recovered(shape):
    turn = cv2.Rodrigues(np.array([0.15, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.array([0.0, 0.35, 0.0]))[0]
    points = np.array([[-shape, -1, 0], [shape, -1, 0], [shape, 1, 0], [-shape, 1, 0]]) @ turn.T + (0, 0, 6)
    corners = points[:, :2] / points[:, 2:] * 1500 / (1920, 1080) + 0.5
    assert screen.proportions(corners, 1920, 1080) == pytest.approx(shape)


def test_flattened_size(save):
    info = dataclasses.replace(save(movie(2)), width=1920, height=1080, display_width=1920, display_height=1080)
    marks = str(screen.Marks(np.array([[.25, .25], [.75, .25], [.75, .75], [.25, .75]])))
    assert output_size(info, Settings(size="1x", corners=marks)) == (960, 540)
    assert output_size(info, Settings(size="1x", corners=marks, shape="4:3")) == (960, 720)
    assert output_size(info, Settings(size="2160p", corners=marks)) == (3840, 2160)


@pytest.mark.parametrize("inset", [0.0, 0.012])
def test_moving_screen_is_followed(save, inset):
    places = walk(40)
    info = save(filmed(movie(40), places))
    # Corners placed inside the edge on purpose must stay that far inside.
    wanted = places + inset * (places.mean(axis=1, keepdims=True) - places)
    marks = screen.Marks(wanted[20], 20 / 30)
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=640)
    result = screen.measure(info, decoder, 30, corners=str(marks), shape="16:9", follow=True, banding=0)
    assert pixels(places - places[20]) > 15
    assert np.percentile(np.abs((result._corners - wanted) * (W, H)), 95) < 1.0


def test_following_survives_darkness(save):
    frames, places = movie(40), walk(40, 1.0)
    frames[12:20] = [np.full_like(f, 9) for f in frames[12:20]]
    info = save(filmed(frames, places))
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=640)
    result = screen.measure(info, decoder, 30, corners=str(screen.Marks(places[0])), shape="16:9", follow=True, banding=0)
    assert pixels(result._corners[25:] - places[25:]) < 1.5


def test_a_tripod_gives_a_perfectly_still_picture(save):
    info = save(filmed(movie(20), [CORNERS] * 20))
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=640)
    result = screen.measure(info, decoder, 30, corners=str(screen.Marks(CORNERS)), shape="16:9", follow=True, banding=0)
    assert np.ptp(result._corners, axis=0).max() == 0


@pytest.mark.parametrize("vertical", [False, True])
def test_bands_are_evened_out(vertical):
    count = 40
    clean, dirty = (filmed([movie(1)[0]] * count, [CORNERS] * count, b, vertical) for b in (0.0, 0.12))
    result = screen.measure(None, dirty, 30, corners="", shape="auto", follow=False, banding=1.0)
    inside = np.s_[120:240, 200:480]
    error = lambda frames: np.mean([np.abs(cv2.blur(a[inside], (9, 9)).astype(float)  # noqa: E731
                                           - cv2.blur(b[inside], (9, 9))).mean() for a, b in zip(frames, clean[10:-10])])
    assert error([result(i, f) for i, f in enumerate(dirty)][10:-10]) < 0.35 * error(dirty[10:-10])


def test_fades_and_cuts_are_not_flicker():
    still, other = movie(1)[0], movie(1, seed=2)[0]
    fade = [(still * (0.3 + 0.02 * i)).astype(np.uint8) for i in range(30)] + [other] * 20
    result = screen.measure(None, fade, 30, corners="", shape="auto", follow=False, banding=1.0)
    changes = [np.abs(result(i, f).astype(float) - f).mean() / f.mean() for i, f in enumerate(fade)]
    assert max(changes[11:19]) < 0.02 and max(changes[30:]) < 0.02


def test_whole_pipeline_shows_the_movie(save, tmp_path, decode):
    frames, places = movie(30), walk(30, 2.0)
    info = save(filmed(frames, places, bands=0.08))
    settings = Settings(corners=str(screen.Marks(places[0])), shape="16:9", banding=1.0, fps="2x", **FAST)
    out = decode(process(info, tmp_path / "o.mp4", settings))[::2]
    assert len(out) == 30 and abs(out[0].shape[1] / out[0].shape[0] - 16 / 9) < 0.02
    for i in (8, 15, 22):
        want = cv2.resize(frames[i], out[i].shape[1::-1], interpolation=cv2.INTER_CUBIC)
        assert np.abs(out[i].astype(int) - want)[8:-8, 8:-8].mean() < 6.5
    before, after = preview_frame(info, 15 / 30, settings)
    assert before.shape == after.shape == out[0].shape
    assert np.abs(after.astype(int) / (257 if after.dtype != np.uint8 else 1) - out[15]).mean() < 5


def test_comparison_clip_pairs_the_straightened_original(save, tmp_path, decode):
    info = save(filmed(movie(12), [CORNERS] * 12))
    settings = Settings(corners=str(screen.Marks(CORNERS)), shape="16:9", contrast=0.3, **FAST)
    out = decode(process(info, tmp_path / "o.mp4", settings, compare="h264"))
    top, bottom = np.split(out[5], 2)
    assert len(out) == 12 and 0.8 < np.corrcoef(top.ravel(), bottom.ravel())[0, 1]


def test_suggestions_ignore_the_dark_room(save):
    faded = [(f * 0.7 + 60).astype(np.uint8) for f in movie(60)]
    info = save(filmed(faded, [CORNERS] * 60))
    result = analyze(info, str(screen.Marks(CORNERS)))
    assert "Greyed blacks" in result["findings"] and "Shaky camera" not in result["findings"]


@pytest.mark.parametrize("bad", [
    {"corners": "1,2,3"}, {"corners": "a"}, {"corners": "0,0,1,0,1,1,0,nan"}, {"corners": "0,0,1,0,1,1,0,2"},
    {"corners": "0,0,0,1,1,1,1,0"}, {"corners": "0,0,1,0,0.2,0.2,0,1"}, {"shape": "3:3"}, {"banding": 2}, {"echo": -1},
    {"corners": ".1,.1,.9,.1,.9,.9,.1,.9", "stabilize": 0.5}])
def test_bad_screen_settings(bad):
    with pytest.raises(SettingsError):
        Settings.parse(bad)


# --- light and color ---

def scenes(count):
    """Different places with some black and some white in each."""
    out = []
    for seed in range(count):
        rng = np.random.default_rng(seed)
        small = rng.uniform(0, 1, (5, 8, 1)) ** 1.6 * rng.uniform(0.55, 1, (5, 8, 3))
        small.reshape(-1, 3)[rng.choice(40, 5, replace=False)] = 0
        small.reshape(-1, 3)[rng.choice(40, 3, replace=False)] = 0.95
        out.append(cv2.resize(small.astype(np.float32), (320, 180), interpolation=cv2.INTER_NEAREST))
    return out


def lit(picture, veil=(0.05, 0.045, 0.035), tint=(1.1, 0.9, 0.6)):
    """A picture on a screen in a room with some light, as a camera sees it."""
    y, x = np.mgrid[-1:1:180j, -1:1:320j]
    room = (1 + 0.25 * x - 0.15 * y)[..., None] * np.array(veil)
    return (np.clip((picture ** 2.2 * 0.8 + room) * tint, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def test_light_of_the_room_and_tint_are_taken_away():
    truth = scenes(24)
    seen = [lit(p) for p in truth]
    light = screenlight.measure(seen)
    assert np.abs(light.veil / (np.array([0.05, 0.045, 0.035]) * (1.1, 0.9, 0.6)) - 1).max() < 0.35
    light = screenlight.Light.load(light.save())
    gap = lambda made: np.mean([np.abs(a - b).mean() for a, b in zip(made, truth)])  # noqa: E731
    before, half, full = (gap([screenlight.Restorer(light, s)(f) / (65535 if s else 255) for f in seen]) for s in (0, 0.5, 1))
    assert full < 0.4 * before and full < half < before
    black = np.mean([(screenlight.Restorer(light, 1)(f) / 65535)[p.max(axis=2) == 0].mean() for f, p in zip(seen, truth)])
    assert black < 0.08 < 0.15 < np.mean([(f / 255)[p.max(axis=2) == 0].mean() for f, p in zip(seen, truth)])


def test_good_colors_hardly_change():
    truth = scenes(24)
    light = screenlight.measure([(p * 255).astype(np.uint8) for p in truth])
    assert np.mean([np.abs(screenlight.Restorer(light, 1)(np.uint16(p * 65535)) / 65535 - p).mean() for p in truth]) < 0.035
    assert screenlight.measure([]) is None and screenlight.measure([np.zeros((90, 160, 3), np.uint8)] * 3) is None


def test_coarse_shadows_do_not_tear_into_patches():
    light = screenlight.Light(np.full(3, (12 / 255) ** 2.2), np.eye(6)[0], np.full(3, 1.5), 1.0, 1.1)
    frame = np.full((360, 640, 3), 12, np.uint8)
    frame[:, 320:] = 14                                                       # one patch of compression next to another
    frame[100:140, 40:80] = 90
    out = screenlight.Restorer(light, 1)(frame) / 257
    row = out[300].mean(axis=1)
    assert row[5] < 3 and row[-5] - row[5] < 9 and np.abs(np.diff(row)).max() < 1.2   # the true curve jumps by 10 at once
    assert out[120, 60].mean() > 90 and np.abs(np.diff(out[120].mean(axis=1))).max() > 60


def test_dark_films_stay_dark():
    truth = [p * (1 if i % 6 == 0 else 0.25) for i, p in enumerate(scenes(24))]
    seen = [lit(p, veil=(0.002, 0.002, 0.002), tint=(1, 1, 1)) for p in truth]
    restorer = screenlight.Restorer(screenlight.measure(seen), 1)
    ratio = np.mean([(restorer(f) / 65535).mean() for f in seen]) / np.mean(truth)
    assert 0.8 < ratio < 1.2


def test_exports_and_previews_get_the_same_colors(save, tmp_path, decode):
    truth = [p for p in scenes(12) for _ in range(5)]
    info = save(filmed([cv2.resize(lit(p), (400, 225)) for p in truth], [CORNERS] * 60))
    settings = Settings.parse({**FAST, "corners": str(screen.Marks(CORNERS)), "shape": "16:9", "screen_color": 1.0, "start": 0.5, "end": 1.5})
    out = decode(process(info, tmp_path / "o.mp4", settings))
    plain = decode(process(info, tmp_path / "p.mp4", Settings.parse(settings.__dict__ | {"screen_color": 0.0})))
    for i in (3, 13, 23):
        want = cv2.resize(truth[15 + i], out[i].shape[1::-1], interpolation=cv2.INTER_AREA) * 255
        assert np.abs(out[i] - want).mean() < 0.55 * np.abs(plain[i] - want).mean()
    after = preview_frame(info, 28 / 30, settings)[1]
    assert np.abs(after / (257 if after.dtype != np.uint8 else 1) - out[13]).mean() < 4
    assert analyze(info, settings.corners)["settings"]["screen_color"] == 1 and "screen_color" not in analyze(info)["settings"]


def test_bright_scenes_light_the_room():
    truth = [p * (1, 0.55, 0.25)[i % 3] for i, p in enumerate(scenes(36))]
    average = lambda p: (p ** 2.2).mean(axis=(0, 1))  # noqa: E731
    seen = [lit(p, veil=0.01 + 0.05 * average(p), tint=(1, 1, 1)) for p in truth]
    light = screenlight.measure(seen)
    assert 0.03 < light.share < 0.075 and screenlight.Light.load(light.save()).share == light.share
    steady = screenlight.measure([lit(p, veil=(0.01,) * 3, tint=(1, 1, 1)) for p in truth])
    assert steady.share < 0.02
    blacks = lambda light: np.mean([(screenlight.Restorer(light, 1)(f) / 257)[p.max(axis=2) == 0].mean() for f, p in zip(seen[::3], truth[::3])])  # noqa: E731
    assert blacks(light) < 0.6 * blacks(dataclasses.replace(light, share=0.0))


def test_fine_tuning_of_the_light():
    light = screenlight.Light(np.full(3, 0.02), np.eye(6)[0], np.ones(3), 1.0, 1.0)
    frame = np.full((180, 320, 3), 60, np.uint8)
    less, usual, more, off = (screenlight.Restorer(light, 1, m)(frame).mean() for m in (-0.5, 0, 0.5, -1))
    assert more < usual < less < off
    for frame in (frame, np.full((180, 320, 3), 60 * 257, np.uint16)):
        out = screenlight.Edges(1.0)(frame) / 257
        assert out.shape == frame.shape and abs(out[90, 160].mean() - 60) < 1 and abs(out[0, 0].mean() / 60 - 2 ** (1 / 2.2)) < 0.03
        assert screenlight.Edges(0.0)(frame) is frame and (screenlight.Edges(-1.0)(frame) / 257)[0, 0].mean() < 50


@pytest.mark.parametrize("bad", [{"room_light": 1.5}, {"edges": -2}, {"match_strength": -0.1}])
def test_bad_fine_tuning(bad):
    with pytest.raises(SettingsError):
        Settings.parse(bad)
