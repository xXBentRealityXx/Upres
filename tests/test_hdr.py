"""Ordinary video turned into HDR, and the other way around."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from test_resume import in_parts, moving  # noqa: F401  (fixture)
from upres import batch, ffmpeg, hdr
from upres.edit import Clip
from upres.pipeline import Settings, SettingsError, default_target, process
from upres.server import Job


def nits(code):
    p = np.asarray(code, float) ** (1 / 78.84375)
    return 10000 * (np.maximum(p - 0.8359375, 0) / (18.8515625 - 18.6875 * p)) ** (1 / 0.1593017578125)


def test_brightness():
    grey = np.repeat(np.linspace(0, 1, 256)[:, None], 3, axis=1)
    for peak in hdr.PEAKS.values():
        out = nits(hdr.convert(grey, peak))[:, 0]
        assert out[0] == 0 and out[-1] == pytest.approx(peak, rel=1e-3) and (np.diff(out) > 0).all()
        middle = grey[:, 0] < 0.55        # as an HDR screen shows ordinary video
        assert np.allclose(out[middle], 203 * grey[middle, 0] ** 2.4, rtol=1e-3, atol=1e-3)


def test_hues_do_not_change():
    from_bt2020 = np.linalg.inv(hdr._TO_BT2020)
    for color in ((1, 0.5, 0.2), (0.3, 0.9, 0.6), (0.9, 0.9, 1)):
        light = nits(hdr.convert(np.array([color]), 1000)) @ from_bt2020.T
        assert np.allclose(light / light.max(), np.array(color) ** 2.4 / max(color) ** 2.4, atol=2e-3)


@pytest.mark.parametrize("codec", ["h265", "av1", "ffv1", "prores"])
def test_file(make, tmp_path, codec):
    folder = tmp_path / "it's [50%], a: test; \u00e9"[:22].replace(":", "")
    folder.mkdir()
    ramp = make("ramp.mkv", "-f", "lavfi", "-i", "gradients=s=320x180:c0=black:c1=white:x0=0:x1=319:y0=0:y1=0:d=0.5:r=24:speed=0.00001",
                "-c:v", "ffv1", "-pix_fmt", "gbrp")
    out = process(ramp, folder / f"o.{ffmpeg.CODECS[codec].extension}",
                  Settings.parse({"model": "none", "size": "1x", "codec": codec, "hdr": "600", "hardware": False, "quality": "best"}))
    found, _ = ffmpeg.run(["-v", "error", "-select_streams", "v", "-show_entries",
                           "stream=pix_fmt,color_transfer,color_primaries,color_space:stream_side_data", "-of", "json", str(out)], tool_name="ffprobe")
    stream = json.loads(found)["streams"][0]
    assert (stream["color_transfer"], stream["color_primaries"], stream["color_space"]) == ("smpte2084", "bt2020", "bt2020nc")
    assert "10" in stream["pix_fmt"]
    info = ffmpeg.probe(str(out))
    assert info.hdr and info.bits == 10 and [p.name for p in folder.iterdir()] == [out.name]
    source, result = (next(iter(ffmpeg.Decoder(ffmpeg.probe(str(p)), ffmpeg.Cleanup(), bits=b)))[90, 8:-8] / top
                      for p, b, top in ((ramp, 8, 255), (out, 16, 65535)))
    assert np.abs(result - hdr.convert(source, 600)).max() < 0.008


def test_where_it_cannot_be_used(make, tmp_path):
    clip = make("flat.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    with pytest.raises(SettingsError, match="H.264"):
        process(clip, tmp_path / "a.mp4", Settings.parse({"model": "none", "codec": "h264", "hdr": "600"}))
    already = make("hdr.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
                   "-color_trc", "smpte2084", "-color_primaries", "bt2020", "-colorspace", "bt2020nc", "-x265-params", "log-level=error")
    with pytest.raises(SettingsError, match="already"):
        process(already, tmp_path / "a.mp4", Settings.parse({"model": "none", "hdr": "600"}))
    with pytest.raises(SettingsError):
        Settings.parse({"hdr": "700"})
    assert not list(tmp_path.iterdir())


def test_name(tmp_path):
    name = default_target(tmp_path / "film.mp4", Settings.parse({"hdr": "1000"})).name
    assert name == "film_2x_hdr.mp4"
    (tmp_path / "film.mp4").touch(), (tmp_path / name).touch()
    assert batch.find_videos([str(tmp_path)])[1] == 1


def test_pausing(moving, tmp_path, decode):  # noqa: F811
    settings = Settings.parse({"model": "none", "size": "1x", "hdr": "400", "hardware": False, "quality": "best", "end": 1.0})
    whole = process(moving(), tmp_path / "a.mp4", settings)
    parts = in_parts(moving(), tmp_path / "b.mp4", settings, {8})
    a, b = decode(whole), decode(parts)
    assert len(a) == len(b) == 25 and max(np.abs(x.astype(int) - y).mean() for x, y in zip(a, b)) < 2.5
    assert ffmpeg.probe(str(parts)).hdr


@pytest.mark.parametrize("codec", ["av1", "h265"])
def test_clips_for_the_window(tmp_path, make, decode, codec):
    """The numbers for HDR arrive as they are, in a clip that claims to be ordinary video."""
    colors = [(0, 0, 0), (60, 60, 60), (255, 255, 255), (200, 60, 40)]
    boxes = ",".join(f"drawbox={i * 80}:{y}:80:180:0x{r:02x}{g:02x}{b:02x}:fill" for i, (r, g, b) in enumerate(colors) for y in (0, 180))
    stacked = make("stacked.mov", "-f", "lavfi", "-i", "color=s=320x360:r=25:d=0.2,format=gbrp", "-vf",
                   f"{boxes},scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le", "-c:v", "ffv1")
    info = ffmpeg.probe(stacked)
    assert ffmpeg.hdr_comparison(Path(stacked), tmp_path / "clip.mp4", info, codec, 1000)
    assert ffmpeg.probe(str(tmp_path / "clip.mp4")).color_transfer == "iec61966-2-1"
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]
    frame = decode(tmp_path / "clip.mp4")[2] / 255
    for i, color in enumerate(colors):
        for y, brightest in ((90, 203), (270, 1000)):
            assert np.abs(frame[y, 80 * i + 40] - hdr.convert(np.array(color) / 255, brightest)).max() < 0.02


def hybrid(rgb):
    """Ordinary colors as an HDR recording in hybrid log-gamma holds them, the opposite of what ``hdr`` does."""
    light = np.clip(rgb, 0, 1) ** 2.4 * hdr.PAPER / 1000 @ hdr._TO_BT2020.T
    scene = light * np.maximum(light @ hdr._LUMA_2020, 1e-9)[..., None] ** (-0.2 / 1.2)
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), 0.17883277 * np.log(np.maximum(12 * scene - 0.28466892, 1e-9)) + 0.55991073)


@pytest.mark.parametrize("is_hybrid", [False, True])
def test_back_to_ordinary_colors(is_hybrid):
    colors = np.random.default_rng(1).random((4000, 3)) * 0.74       # below where highlights are squeezed
    codes = hybrid(colors) if is_hybrid else hdr.convert(colors, 203)
    assert np.abs(hdr.flatten(codes, is_hybrid) - colors).max() < 1e-4
    grey = hdr.flatten(np.repeat(np.linspace(0, 1, 200)[:, None], 3, axis=1), is_hybrid)
    assert (np.diff(grey[:, 0]) > -1e-9).all() and grey[0, 0] == 0 and grey[-1, 0] == pytest.approx(1) and np.ptp(grey, axis=1).max() < 1e-3
    # Vivid colors that ordinary screens do not have stay the same hue, as well as that goes.
    vivid = hdr.flatten(np.array([[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]]), is_hybrid)
    assert (vivid.argmax(axis=1) == [0, 1, 2]).all() and vivid.min() >= 0


@pytest.fixture
def bright(make, tmp_path):
    """The same picture in ordinary video, PQ and hybrid log-gamma, with its colors."""
    source = "testsrc2=s=320x180:r=25:d=1,lutrgb=r=val*0.45+60:g=val*0.45+60:b=val*0.45+60,gblur=2"
    out = {"": make("sdr.mkv", "-f", "lavfi", "-i", source, "-c:v", "ffv1", "-pix_fmt", "gbrp")}
    for name, change in (("smpte2084", lambda rgb: hdr.convert(rgb, 203)), ("arib-std-b67", hybrid)):
        (tmp_path / f"{name}.cube").write_text(hdr._cube(change))
        out[name] = make(f"{name}.mkv", "-f", "lavfi", "-i", source, "-vf",
                         f"format=gbrp16le,lut3d=file={tmp_path / name}.cube:interp=tetrahedral,scale=out_color_matrix=bt2020:out_range=tv,"
                         f"format=yuv444p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc={name}:range=tv", "-c:v", "ffv1")
    return out


def middle(path, standard=False, **options):
    frames = ffmpeg.Decoder(ffmpeg.framed(ffmpeg.probe(str(path)), 0, "", standard), ffmpeg.Cleanup(), start=0.4, duration=0.1, **options)
    try:
        return next(iter(frames)).astype(float) / (65535 if frames.dtype != np.uint8 else 255)
    finally:
        frames.close()


@pytest.mark.parametrize("name", ["smpte2084", "arib-std-b67"])
def test_hdr_read_as_ordinary_video(bright, tmp_path, name):
    right, info = middle(bright[""]), ffmpeg.probe(bright[name])
    assert info.hdr and not ffmpeg.framed(info, standard=True).hdr
    assert np.abs(middle(bright[name], True, bits=16) - right).mean() < 0.012 < 0.05 < np.abs(middle(bright[name]) - right).mean()
    small = middle(bright[name], True, small_width=80)
    assert small.shape == (45, 80, 3) and np.abs(small - middle(bright[""], small_width=80)).mean() < 0.02
    assert np.abs(middle(bright[name], True, grey_width=80) - middle(bright[""], grey_width=80)).mean() < 0.03
    # Turned and cropped as well, and in the pictures for scrubbing.
    part = ffmpeg.framed(info, 90, "0,0.25,1,0.75", True)
    assert part.tone == name and not part.hdr and ffmpeg.framed(part, 0, "", True).tone == name
    for shown in (part, ffmpeg.framed(info, standard=True)):
        picture = cv2.imdecode(np.frombuffer(ffmpeg.still(shown, 0.42), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        assert picture.shape[:2] == (shown.height, shown.width)
    assert np.abs(picture / 255 - right).mean() < 0.02

    # What did not work before does now, and the result says what it is.
    settings = {"model": "none", "size": "1x", "quality": "best", "hardware": False, "hdr": "standard"}
    out = process(bright[name], tmp_path / "out.mp4", Settings.parse(settings))
    made = ffmpeg.probe(str(out))
    assert (made.color_transfer, made.color_primaries, made.hdr, made.bits) == ("bt709", "bt709", False, 10)
    assert np.abs(middle(out) - right).mean() < 0.015
    warm = process(bright[name], tmp_path / "warm.mp4", Settings.parse(settings | {"warmth": 0.5, "end": 0.2}))
    assert middle_red(warm) > middle_red(out) + 0.01
    assert default_target(tmp_path / "film.mp4", Settings.parse(settings)).name == "film_clean.mp4"


def middle_red(path):
    frame = next(iter(ffmpeg.Decoder(ffmpeg.probe(str(path)), ffmpeg.Cleanup()))).astype(float) / 255
    return frame[..., 0].mean() - frame[..., 2].mean()


def test_ordinary_video_is_left_alone(bright):
    info = ffmpeg.probe(bright[""])
    assert ffmpeg.framed(info, standard=True) == info
    assert np.array_equal(middle(bright[""], True), middle(bright[""]))


def test_joining_hdr_with_ordinary_video(bright, tmp_path):
    settings = Settings.parse({"model": "none", "size": "1x", "hardware": False, "hdr": "standard"})
    out = process([Clip(bright["smpte2084"], settings), Clip(bright[""], settings)], tmp_path / "both.mp4")
    assert not ffmpeg.probe(str(out)).hdr
    frames = np.stack(list(ffmpeg.Decoder(ffmpeg.probe(str(out)), ffmpeg.Cleanup()))).astype(float)
    assert len(frames) == 50 and np.abs(frames[10] - frames[35]).mean() < 4


def test_several_videos_with_colors_to_restore(bright):
    """Among several videos that are exported together, HDR ones are converted if their colors are to be repaired."""
    def examined(path, **settings):
        job = Job("j1", path, Settings.parse({"model": "none", **settings}), Path("out.mp4"))
        job.prepare()
        return job.settings

    good = examined(bright["smpte2084"], screen_color=1.0, corners="0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9,0")
    assert (good.hdr, good.screen_color) == ("standard", 1.0)
    kept = examined(bright["smpte2084"], warmth=0.5, hdr="600")
    assert (kept.hdr, kept.warmth) == ("off", 0.0)
    asked = examined(bright["smpte2084"], warmth=0.5, hdr="standard")
    assert (asked.hdr, asked.warmth) == ("standard", 0.5)
    assert examined(bright[""], warmth=0.5, hdr="600").hdr == "600"
