"""Matching the colors of a video to a good picture."""

import dataclasses
import json
import subprocess
import urllib.parse

import cv2
import numpy as np
import pytest

from test_server import call, wait  # noqa: F401
from upres import ffmpeg, match, pipeline
from upres.pipeline import Settings, SettingsError, preview_frame, process

FAST = {"model": "none", "size": "1x", "codec": "h264", "quality": "best", "hardware": False}
PLACES = np.stack(np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 36)), axis=-1).reshape(-1, 2)


def scene(seed, width=960, height=540):
    """Shapes in many colors, with grey and dark ones among them."""
    rng = np.random.default_rng(seed)
    out = np.full((height, width, 3), 60, np.uint8)
    for _ in range(260):
        color = rng.integers(0, 256, 3) if rng.random() < 0.7 else np.repeat(rng.integers(0, 256), 3)
        x, y, size = rng.integers(0, width), rng.integers(0, height), rng.integers(8, 90)
        cv2.rectangle(out, (int(x), int(y)), (int(x + size), int(y + rng.integers(8, 90))), color.tolist(), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(out, (0, 0), 1)


def spoil(picture):
    """How a recording looks: bluish, flat, and darker at the edges."""
    height, width = picture.shape[:2]
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    light = (picture / 255) ** 2.2 @ np.array([[0.8, 0.1, 0.02], [0.06, 0.8, 0.06], [0.05, 0.2, 0.75]]).T
    codes = (light * (2 ** (-0.5 * x * x))[..., None]) ** (0.85 / 2.2)
    return np.uint8(np.round(255 * np.clip(codes * 0.9, 0, 1)))


def error(a, b):
    return np.abs(a.astype(float) - b.astype(float)).mean()


def small(picture):
    return cv2.resize(picture, (64, 36), interpolation=cv2.INTER_AREA).reshape(-1, 3) / 255


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """Two scenes of a second each."""
    path = tmp_path_factory.mktemp("match") / "film.mkv"
    scenes = [scene(1), scene(2)]
    frames = [np.roll(spoil(s), 3 * i, axis=1) for s in scenes for i in range(12)]
    subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540", "-r", "12", "-i", "-",
                    "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv444p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", str(path)],
                   input=b"".join(map(bytes, frames)), check=True)
    return ffmpeg.probe(str(path)), scenes


def test_learns_the_colors_of_one_scene_for_another():
    learned = match.fit([(small(spoil(scene(1))), small(scene(1)), PLACES)])
    for seed in (1, 5, 6):
        before, good = small(spoil(scene(seed))), small(scene(seed))
        assert error(learned.codes(before, PLACES), good) < 0.25 * error(before, good)


def test_frames_are_corrected_like_single_colors():
    learned = match.fit([(small(spoil(scene(1))), small(scene(1)), PLACES)])
    again = match.Match.parse(str(learned))
    frame = spoil(scene(3, 640, 360))
    y, x = np.mgrid[-1:1:360j, -1:1:640j]
    exact = again.codes(frame / 255, np.stack([x, y], axis=-1))
    for given in (frame, frame.astype(np.uint16) * 257):
        out = match.Matcher(str(learned))(given)
        assert out.dtype == np.uint16 and np.abs(out / 65535 - exact).max() < 0.02
    assert match.Matcher("")(frame) is frame


def test_same_colors_stay_the_same():
    same = match.fit([(small(scene(1)), small(scene(1)), PLACES)])
    assert error(same.codes(small(scene(4)), PLACES), small(scene(4))) < 0.004


@pytest.mark.parametrize("text", ["1,2,3", "x", ",".join(["nan"] * 45), ",".join(["99"] * 45), ",".join(["1"] * 44) + ",1e9"])
def test_refuses_what_it_did_not_make(text):
    with pytest.raises(SettingsError, match="match"):
        Settings.parse({"match": text})


def test_finds_the_moment_and_uses_it_for_the_whole_video(film, tmp_path):
    info, scenes = film
    # The good picture has another size, black bars, and is of frame 4.
    picture = cv2.copyMakeBorder(cv2.resize(np.roll(scenes[0], 12, axis=1), (1280, 720)), 60, 60, 0, 0, cv2.BORDER_CONSTANT)
    pairs, time_ = pipeline.match_picture(info, Settings.parse(FAST), picture, 0.8)
    assert time_ < 1        # the first scene, whose frames all show the same, only moved
    settings = Settings.parse(FAST | {"match": str(match.fit(pairs))})
    process(info, tmp_path / "out.mkv", settings)
    decoder = ffmpeg.Decoder(ffmpeg.probe(str(tmp_path / "out.mkv")), ffmpeg.Cleanup())
    frames = list(decoder)
    assert len(frames) == 24
    for i in (2, 9, 14, 22):
        good = np.roll(scenes[i // 12], 3 * (i % 12), axis=1)
        assert error(frames[i], good) < 0.35 * error(np.roll(spoil(scenes[i // 12]), 3 * (i % 12), axis=1), good)
    before, after = preview_frame(info, 14.5 / 12, settings)
    assert error(before, frames[14]) > 10 and error(after / 257 if after.dtype == np.uint16 else after, frames[14]) < 3


def test_finds_what_is_sharp_in_a_single_frame(tmp_path):
    clear, frames = scene(8, 640, 360), []
    for i in range(24):
        length = 1 + 14 * abs(i - 13)
        frames.append(clear if length == 1 else cv2.blur(clear, (min(length, 199), 1)))
    subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", "24", "-i", "-",
                    "-c:v", "libx264", "-crf", "8", str(tmp_path / "fast.mkv")], input=b"".join(map(bytes, frames)), check=True)
    _pairs, time_ = pipeline.match_picture(ffmpeg.probe(str(tmp_path / "fast.mkv")), Settings.parse(FAST), clear, 0.2)
    assert int(time_ * 24) == 13


def test_a_picture_of_something_else_is_refused(film):
    with pytest.raises(SettingsError, match="not found here"):
        pipeline.match_picture(film[0], Settings.parse(FAST), scene(77), 1.0)
    with pytest.raises(SettingsError, match="HDR"):
        pipeline.match_picture(dataclasses.replace(film[0], color_transfer="smpte2084"), Settings.parse(FAST), scene(1), 1.0)


def test_in_the_window(call, film):  # noqa: F811
    info, scenes = film
    media = call("/api/open", {"path": info.path})[1]

    def send(picture, more=0, time_=0.3):
        about = urllib.parse.urlencode({"name": "good.png", "id": media["id"], "time": time_, "more": more, "settings": json.dumps(FAST)})
        data = picture if isinstance(picture, bytes) else cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1].tobytes()
        return call(f"/api/match?{about}", raw=data)

    def finished(answer):
        assert answer[0] == 200, answer
        return wait(lambda: (s := call(f"/api/preview/{answer[1]['id']}")[1])["state"] != "running" and s)

    first = finished(send(scenes[0]))
    assert first["state"] == "done" and first["found"]["pictures"] == 1 and first["found"]["time"] < 1
    both = finished(send(scenes[1], more=1, time_=1.2))
    assert both["found"]["pictures"] == 2 and both["found"]["match"] != first["found"]["match"]
    assert finished(send(scenes[0]))["found"] == first["found"]             # starts over
    assert "not found here" in finished(send(scene(9)))["error"]
    assert send(b"no picture") == (400, {"error": "This picture could not be read. Use a PNG, JPEG or WebP file."})
    preview = call("/api/preview", {"id": media["id"], "settings": FAST | {"match": first["found"]["match"]}, "time": 0.5})
    assert finished(preview)["state"] == "done"


def test_on_the_command_line(film, tmp_path, capsys):
    from upres import cli

    info, scenes = film
    cv2.imwrite(str(tmp_path / "good.png"), cv2.cvtColor(scenes[0], cv2.COLOR_RGB2BGR))
    common = ["run", info.path, "--model", "none", "--size", "1x", "--codec", "h264", "--software", "--overwrite", "-o", str(tmp_path / "out.mkv")]
    assert cli.main([*common, "--match", f"{tmp_path / 'good.png'}@0:00.2"]) == 0
    assert "found that picture at 0." in capsys.readouterr().out
    assert cli.main([*common, "--match", "good.png"]) == 1
    assert cli.main([*common, "--match", f"{tmp_path / 'none.png'}@1"]) == 1


# --- trailers ---

def encoded(path, frames, fps, *extra):
    height, width = frames[0].shape[:2]
    subprocess.run([ffmpeg.tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", *extra, str(path)],
                   input=b"".join(map(bytes, frames)), check=True)
    return ffmpeg.probe(str(path))


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    """Eight scenes of 5 seconds, and a trailer with four of them in another order, black bars, a title, a scene from elsewhere
    and one scene in wrong colors."""
    folder = tmp_path_factory.mktemp("trailer")
    scenes = [scene(s, 640, 360) for s in range(20, 28)]
    long = encoded(folder / "long.mp4", [np.roll(spoil(s), i, axis=1) for s in scenes for i in range(40)], 8, "-g", "8")
    title = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(title, "THIS SUMMER", (120, 250), 0, 2, (230, 230, 230), 5)
    frames = []
    for seed, first in ((6, 10), (1, 8), (None, 0), (4, 16), (99, 0), (3, 12), (5, 20)):
        shot = scenes[seed] if seed in range(8) else scene(77, 640, 360)
        shot = shot[..., ::-1] if seed == 5 else shot
        frames += [title if seed is None else cv2.copyMakeBorder(np.roll(shot, first + i, axis=1), 60, 60, 0, 0, cv2.BORDER_CONSTANT) for i in range(8)]
    encoded(folder / "trailer.mp4", frames, 8)
    return long, folder / "trailer.mp4", scenes


def test_a_trailer_is_matched(movie):
    long, path, scenes = movie
    said = []
    pairs, times = pipeline.match_video(long, Settings.parse(FAST), str(path), said.append)
    assert sorted(int(t // 5) for t in times) == [1, 3, 4, 6]                # not the wrong colors, nor the scene from elsewhere
    assert all(5 / 8 < t % 5 < 4 for t in times) and any("Searching the whole video" in s for s in said)
    learned = match.fit(pairs)
    for unseen in (scenes[0], scenes[2], scenes[7]):
        before, good = small(spoil(unseen)), small(unseen)
        assert error(learned.codes(before, PLACES), good) < 0.3 * error(before, good)


def test_a_wrong_trailer(movie, tmp_path):
    long, _path, _scenes = movie
    encoded(tmp_path / "other.mp4", [np.roll(scene(s, 640, 360), i, axis=1) for s in (50, 51) for i in range(8)], 8)
    with pytest.raises(SettingsError, match="No scene of this trailer"):
        pipeline.match_video(long, Settings.parse(FAST), str(tmp_path / "other.mp4"))
    (tmp_path / "text.mp4").write_text("nothing")
    with pytest.raises(ffmpeg.FFmpegError):
        pipeline.match_video(long, Settings.parse(FAST), str(tmp_path / "text.mp4"))


def test_a_trailer_in_the_window(call, movie):  # noqa: F811
    long, path, _scenes = movie
    media = call("/api/open", {"path": long.path})[1]
    about = urllib.parse.urlencode({"name": "trailer.mp4", "id": media["id"], "time": 21, "settings": json.dumps(FAST)})
    status, view = call(f"/api/match/trailer?{about}", raw=path.read_bytes())
    assert status == 200
    done = wait(lambda: (s := call(f"/api/preview/{view['id']}")[1])["state"] != "running" and s, 60)
    assert done["state"] == "done" and done["found"]["pictures"] == 4 and 20 < done["found"]["time"] < 25
    bad = call(f"/api/match/trailer?{about}", raw=b"nothing")[1]
    done = wait(lambda: (s := call(f"/api/preview/{bad['id']}")[1])["state"] != "running" and s)
    assert done["state"] == "failed" and done["error"]


def test_a_trailer_on_the_command_line(movie, tmp_path, capsys):
    from upres import cli

    long, path, _scenes = movie
    common = ["run", long.path, "--model", "none", "--size", "1x", "--codec", "h264", "--software", "--overwrite", "-o", str(tmp_path / "out.mkv")]
    assert cli.main([*common, "--match-trailer", str(path), "--match-strength", "0.5"]) == 0
    assert "found 4 scenes of the trailer" in capsys.readouterr().out


def test_the_strength_of_the_match():
    learned = str(match.fit([(small(spoil(scene(1))), small(scene(1)), PLACES)]))
    frame = np.uint16(spoil(scene(3, 640, 360))) * 257
    full, half, none = (match.Matcher(learned, s)(frame).astype(float) for s in (1, 0.5, 0))
    assert np.array_equal(none, frame) and np.abs(half - (full + frame) / 2).max() < 2
