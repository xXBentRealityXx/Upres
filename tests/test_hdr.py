"""Ordinary video turned into HDR."""

import json
from pathlib import Path

import numpy as np
import pytest

from test_resume import in_parts, moving  # noqa: F401  (fixture)
from upres import batch, ffmpeg, hdr
from upres.pipeline import Settings, SettingsError, default_target, process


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
