"""End-to-end checks on the kinds of files people really have."""

import json
import threading
import time
from fractions import Fraction

import cv2
import numpy as np
import pytest

from upres import ffmpeg
from upres.analyze import analyze, detect_interlacing
from upres.pipeline import (Cancelled, Settings, SettingsError, default_target, output_size, preview_frame,
                            process)

FAST = {"codec": "h264", "quality": "smaller", "hardware": False}
# Each frame's brightness encodes its number, so lost or repeated frames are detectable.
COUNTER = "color=black:s=160x120:r=25,format=yuv444p,geq=lum='16+4*N':cb=128:cr=128"


def streams(path):
    out, _ = ffmpeg.run(["-v", "error", "-show_streams", "-of", "json", str(path)], tool_name="ffprobe")
    return json.loads(out)["streams"]


def numbers(frames):
    """Recover frame numbers from COUNTER brightness (video-range luma to full-range RGB)."""
    return [round(float(f[20:-20, 20:-20].mean()) * 219 / 255 / 4) for f in frames]


def test_every_frame_survives_in_order(make, tmp_path, decode):
    clip = make("count.mkv", "-f", "lavfi", "-i", COUNTER, "-t", "2", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(size="2x", flicker=0, denoise=0.5, **FAST))
    frames = decode(out)
    assert frames[0].shape == (240, 320, 3)
    assert numbers(frames) == list(range(50))


@pytest.mark.parametrize("start,end,expected", [(0.4, 1.2, range(10, 30)), (1.6, 0, range(40, 50))])
def test_trim_is_frame_accurate(make, tmp_path, decode, start, end, expected):
    clip = make("count264.mp4", "-f", "lavfi", "-i", COUNTER, "-t", "2", "-c:v", "libx264", "-g", "250",
                "-qp", "4", "-pix_fmt", "yuv420p")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", start=start, end=end, **FAST))
    assert numbers(decode(out)) == list(expected)


@pytest.mark.parametrize("frame", [0, 1, 17, 49])
@pytest.mark.parametrize("denoise", [0, 1])
def test_preview_shows_the_requested_frame(make, frame, denoise):
    clip = ffmpeg.probe(make("count.mkv", "-f", "lavfi", "-i", COUNTER, "-t", "2", "-c:v", "ffv1"))
    before, after = preview_frame(clip, frame / 25, Settings(size="2x", denoise=denoise))
    assert numbers([before, after]) == [frame, frame]


def test_audio_stays_in_sync_after_trimming(make, tmp_path, decode):
    # White flash and beep together at 2.0 s.
    clip = make("sync.mp4", "-f", "lavfi", "-i", "color=black:s=160x120:r=25,drawbox=c=white:t=fill:enable='between(t,2,2.2)'",
                "-f", "lavfi", "-i", "sine=1000:r=48000,volume='between(t,2,2.2)':eval=frame", "-t", "4",
                "-c:v", "libx264", "-g", "100", "-c:a", "aac", "-pix_fmt", "yuv420p")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", start=1.2, end=3, **FAST))
    flash = next(i for i, f in enumerate(decode(out)) if f.mean() > 128) / 25
    raw, _ = ffmpeg.run(["-v", "error", "-i", str(out), "-ac", "1", "-ar", "48000", "-f", "s16le", "-"], binary=True)
    loud = np.abs(np.frombuffer(raw, "<i2").astype(int)) > 1000
    assert flash == pytest.approx(0.8, abs=0.001)
    assert np.argmax(loud) / 48000 == pytest.approx(flash, abs=0.045)


def test_late_starting_video_keeps_sync(make, tmp_path, decode):
    clip = make("late.mkv", "-itsoffset", "0.4", "-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=1",
                "-f", "lavfi", "-i", "sine=d=1.4", "-c:v", "ffv1", "-c:a", "aac")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", **FAST))
    assert len(decode(out)) == pytest.approx(35, abs=1)


def test_variable_frame_rate_keeps_duration(make, tmp_path):
    clip = make("vfr.mkv", "-f", "lavfi", "-i", "testsrc=s=160x120:r=30:d=3", "-vf",
                "select='if(lt(t,1),1,not(mod(n,3)))'", "-fps_mode", "vfr", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", **FAST))
    assert float(streams(out)[0]["duration"]) == pytest.approx(3, abs=0.15)


def test_ntsc_rate_is_exact(make):
    clip = make("ntsc.mp4", "-f", "lavfi", "-i", "testsrc=s=160x120:r=30000/1001:d=1", "-c:v", "libx264")
    assert ffmpeg.probe(clip).fps == Fraction(30000, 1001)


def test_interlaced_video_is_detected_and_repaired(make, tmp_path, decode):
    moving = "testsrc2=s=720x480:r=60:d=3"
    clip = make("interlaced.mkv", "-f", "lavfi", "-i", moving, "-vf", "interlace=scan=tff:lowpass=0",
                "-c:v", "ffv1")
    info = ffmpeg.probe(clip)
    assert detect_interlacing(info) == ("on", True)
    assert "Interlaced" in analyze(info)["findings"]

    def combing(frame):
        f = frame.astype(int)
        return np.abs(f[1:-1:2] * 2 - f[:-2:2] - f[2::2])[:200].mean()

    out = process(info, tmp_path / "a.mp4", Settings(model="none", size="1x", **FAST))
    assert combing(decode(out)[20]) < 0.7 * combing(decode(clip)[20])
    double = process(info, tmp_path / "b.mp4", Settings(model="none", size="1x", deinterlace="double", end=1, **FAST))
    assert ffmpeg.probe(str(double)).fps == 60
    assert len(decode(double)) == 60


def test_bottom_field_first_is_recognised(make):
    clip = make("bff.mkv", "-f", "lavfi", "-i", "testsrc2=s=720x480:r=60:d=3", "-vf",
                "interlace=scan=bff:lowpass=0", "-c:v", "ffv1")
    assert detect_interlacing(ffmpeg.probe(clip)) == ("on", False)


def test_telecined_film_returns_to_24_fps(make, tmp_path, decode):
    clip = make("telecine.mkv", "-f", "lavfi", "-i", "testsrc2=s=720x480:r=24000/1001:d=4", "-vf",
                "telecine=pattern=23", "-c:v", "ffv1")
    info = ffmpeg.probe(clip)
    assert detect_interlacing(info)[0] == "telecine"
    out = process(info, tmp_path / "o.mp4", Settings(model="none", size="1x", **FAST))
    assert ffmpeg.probe(str(out)).fps == Fraction(24000, 1001)
    assert len(decode(out)) == pytest.approx(96, abs=2)


def test_progressive_video_is_left_alone(make):
    clip = make("progressive.mkv", "-f", "lavfi", "-i", "testsrc2=s=720x480:r=25:d=3", "-c:v", "ffv1")
    assert detect_interlacing(ffmpeg.probe(clip))[0] == "off"


def test_anamorphic_video_becomes_square_pixels(make, tmp_path):
    clip = make("dvd.mkv", "-f", "lavfi", "-i", "testsrc=s=720x576:r=25:d=0.4", "-vf", "setsar=64/45", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(size="1x", **FAST))
    video = streams(out)[0]
    assert (video["width"], video["height"], video["sample_aspect_ratio"]) == (1024, 576, "1:1")


def test_rotated_phone_video(make, tmp_path, decode):
    flat = make("flat.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    clip = make("rotated.mp4", "-display_rotation", "90", "-i", flat, "-c", "copy")
    info = ffmpeg.probe(clip)
    assert (info.width, info.height) == (180, 320)
    out = process(info, tmp_path / "o.mp4", Settings(size="2x", **FAST))
    assert decode(out)[0].shape == (640, 360, 3)
    assert output_size(info, Settings(size="2160p")) == (2160, 3840)


def test_odd_dimensions(make, tmp_path, decode):
    clip = make("odd.mkv", "-f", "lavfi", "-i", "testsrc=s=321x181:r=25:d=0.2", "-pix_fmt", "yuv444p", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(size="1x", **FAST))
    assert decode(out)[0].shape == (180, 320, 3)


@pytest.mark.parametrize("matrix", ["bt709", "smpte170m"])
def test_colors_are_preserved(make, tmp_path, decode, matrix):
    clip = make(f"color_{matrix}.mkv", "-f", "lavfi", "-i", "color=0xC04020:s=160x120:r=25:d=0.2", "-vf",
                f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv444p", "-colorspace", matrix, "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(size="2x", **{**FAST, "quality": "best"}))
    assert np.abs(decode(out)[0][60, 60].astype(int) - [0xC0, 0x40, 0x20]).max() <= 3
    assert streams(out)[0]["color_space"] == "bt709"


def test_hdr_stays_ten_bit(make, tmp_path, decode):
    clip = make("hdr.mkv", "-f", "lavfi", "-i", "gradients=s=320x180:r=25:d=0.4,format=yuv420p10le", "-c:v", "ffv1",
                "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "smpte2084")
    out = process(clip, tmp_path / "o.mp4", Settings(size="2x", codec="h265", hardware=False, quality="best"))
    video = streams(out)[0]
    assert video["pix_fmt"] == "yuv420p10le"
    assert (video["color_space"], video["color_primaries"], video["color_transfer"]) == ("bt2020nc", "bt2020", "smpte2084")
    assert len(np.unique(decode(out, bits=16)[0])) > 256


@pytest.mark.parametrize("codec", ["h265", "av1", "prores", "ffv1"])
def test_every_format_with_audio_and_subtitles(make, tmp_path, codec):
    text = tmp_path / "s.srt"
    text.write_text("1\n00:00:00,000 --> 00:00:00,300\nhello\n")
    clip = make(f"rich_{codec}.mkv", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-f", "lavfi", "-i", "sine=d=0.4",
                "-i", str(text), "-map", "0", "-map", "1", "-map", "1", "-map", "2", "-c:v", "ffv1",
                "-c:a:0", "flac", "-c:a:1", "aac", "-c:s", "srt")
    settings = Settings(model="none", size="1x", codec=codec, hardware=False)
    out = process(clip, default_target(clip, settings, tmp_path), settings)
    assert [s["codec_type"] for s in streams(out)] == ["video", "audio", "audio", "subtitle"]
    assert not list(tmp_path.glob("*.part"))


def test_compare_clip_pairs_the_same_frames(make, tmp_path, decode):
    clip = make("count.mkv", "-f", "lavfi", "-i", COUNTER, "-t", "2", "-c:v", "ffv1")
    out = process(clip, tmp_path / "c.mp4", Settings(size="2x", start=0.4, end=1.0, denoise=0.5, **FAST), compare="h264")
    frames = decode(out)
    assert numbers([f[:240] for f in frames]) == numbers([f[240:] for f in frames]) == list(range(10, 25))


def test_cancel_leaves_nothing_behind(make, tmp_path):
    clip = make("long.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=20", "-c:v", "libx264")
    cancel = threading.Event()
    before = threading.active_count()
    with pytest.raises(Cancelled):
        process(clip, tmp_path / "o.mp4", Settings(size="2x", denoise=0.5, **FAST), cancel=cancel,
                on_frame=lambda *_: cancel.set())
    assert not list(tmp_path.iterdir())
    # Workers finish the frame they are on, then every one of them must exit.
    deadline = time.monotonic() + 5
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert threading.active_count() <= before


def test_source_is_never_overwritten(make):
    clip = make("flat.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    with pytest.raises(SettingsError, match="overwrite the original"):
        process(clip, clip, Settings())


def test_unwritable_target_reports_an_error(make, tmp_path):
    clip = make("flat.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    (tmp_path / "o.mp4").mkdir()
    with pytest.raises(OSError):
        process(clip, tmp_path / "o.mp4", Settings(model="none", **FAST))


def test_not_a_video(tmp_path):
    fake = tmp_path / "x.mp4"
    fake.write_text("hello")
    with pytest.raises(ffmpeg.FFmpegError):
        ffmpeg.probe(str(fake))


@pytest.mark.parametrize("bad", [{"model": "x"}, {"denoise": 2}, {"size": "big"}, {"nope": 1}, {"denoise": "a"},
                                 {"start": 5, "end": 2}, {"slow": 3}, {"fps": "1000"}, {"faces": 2}, {"hum": 1},
                                 {"hardware": "yes"}, {"denoise": float("nan")}])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(SettingsError):
        Settings.parse(bad)


@pytest.mark.parametrize("changes", [
    {}, {"denoise": 0.9}, {"deblock": 0.6}, {"deinterlace": "double"}])
def test_pictures_to_watch_come_with_their_original(make, tmp_path, changes):
    """The bar moves every frame, so a pair from different moments would not line up."""
    clip = make("bar.mp4", "-f", "lavfi", "-i", "color=gray:s=320x180:r=25:d=1.2", "-f", "lavfi", "-i",
                "color=white:s=24x180:r=25:d=1.2", "-filter_complex", "overlay=x=n*8", "-c:v", "libx264", "-qp", "8", "-pix_fmt", "yuv420p")
    seen = []
    process(clip, tmp_path / "out.mp4", Settings.parse({"model": "none", "size": "1x", "codec": "h264", "hardware": False, **changes}),
                     on_frame=lambda picture, before, time: seen.append((picture, before(), time)))
    where = lambda p: np.average(np.arange(320), weights=np.clip(p[90, :, 0].astype(float) - 170, 0, None) + 1e-9)  # noqa: E731
    assert len(seen) >= 14
    for picture, before, time in seen:
        assert where(picture) == pytest.approx(where(before), abs=3)
        assert where(before) == pytest.approx(time * 25 * 8 + 11.5, abs=9)


# --- Reading with the graphics card ---

@pytest.fixture
def cards(monkeypatch):
    """Pretend that there is a graphics card. FFmpeg takes "none" as one, and then uses the processor."""
    def use(*names):
        monkeypatch.setattr(ffmpeg, "_CARDS", names)
        monkeypatch.setattr(ffmpeg, "_found", {})
        monkeypatch.setattr(ffmpeg, "_LARGE", 0)
    return use


def test_a_graphics_card_is_used_only_if_it_works_and_is_faster(make, cards, monkeypatch):
    info = ffmpeg.probe(make("watch.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p"))
    right = list(ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80))
    cards("no-such-card", "none")
    assert set(ffmpeg.compare_reading(info)) == {"", "none"}

    for speed, chosen in ((3.0, "none"), (1.1, "")):
        cards("none")
        monkeypatch.setattr(ffmpeg, "compare_reading", lambda _info: {"": 100.0, "none": 100.0 * speed})
        watched = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80)
        assert watched._card == chosen
        assert np.array_equal(list(watched), right) and not watched.gave_up
        assert ffmpeg.Decoder(info, ffmpeg.Cleanup())._card == ""         # full pictures


def test_the_processor_takes_over_from_a_graphics_card(make, monkeypatch):
    info = ffmpeg.probe(make("watch.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p"))
    right = list(ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80))
    missing = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80, card="no-such-card")
    assert np.array_equal(list(missing), right) and missing.gave_up

    broken = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80, card="none")
    seen = []
    for number, frame in enumerate(broken):
        seen.append(frame)
        if number == 30:       # it fails in the middle
            broken._ffmpeg.process.kill()
    assert np.array_equal(seen, right) and broken.gave_up

    closed = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=80, card="none")
    frames = iter(closed)
    next(frames)
    closed.close()
    assert len(list(frames)) < 100 and not closed.gave_up


def test_pictures_for_scrubbing_have_the_right_colors(make):
    clip = make("hd.mp4", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=25:d=0.2", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p",
                "-c:v", "libx264", "-crf", "4", "-colorspace", "bt709")
    info = ffmpeg.probe(clip)
    picture = cv2.imdecode(np.frombuffer(ffmpeg.still(info, 0), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(float)
    assert np.abs(picture - next(iter(ffmpeg.Decoder(info, ffmpeg.Cleanup())))).mean() < 3
