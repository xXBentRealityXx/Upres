import numpy as np
import pytest

from upres import ffmpeg
from upres.analyze import analyze
from upres.color import ColorGrade
from upres.pipeline import Settings, SettingsError, preview_frame, process

FAST = {"codec": "h264", "quality": "best", "hardware": False, "size": "1x", "model": "none"}


def picture():
    """Grey ramp above red, skin, green and blue patches, as 0..1 RGB."""
    image = np.zeros((120, 160, 3))
    image[:60] = np.linspace(0, 1, 160)[None, :, None]
    for i, color in enumerate([(0.75, 0.1, 0.1), (0.85, 0.65, 0.52), (0.2, 0.55, 0.2), (0.15, 0.25, 0.6)]):
        image[60:, i * 40:(i + 1) * 40] = color
    return image


def to16(image):
    return np.round(np.clip(image, 0, 1) * 65535).astype(np.uint16)


def patches(frame):
    return [frame[90, 20 + 40 * i] / 65535 for i in range(4)]


def vividness(color):
    return (color.max() - color.min()) / color.max()


FADED = 0.16 + 0.7 * picture()


def test_neutral_settings_change_nothing():
    frame = to16(picture())
    assert ColorGrade()(frame) is frame


def test_deepen_blacks_reaches_true_black():
    out = ColorGrade(blacks=1)(to16(FADED))
    assert to16(FADED).min() > 10000
    assert out.min() < 700
    half = ColorGrade(blacks=0.5)(to16(FADED)).min()
    assert out.min() < half < to16(FADED).min()


def test_deepen_blacks_ignores_letterbox_bars():
    boxed = FADED.copy()
    boxed[:15] = boxed[-15:] = 0
    out = ColorGrade(blacks=1)(to16(boxed))
    assert out[20:100].min() < 1500


def test_restore_reds_moves_red_but_not_skin():
    frame = to16(FADED)
    red, skin, green, blue = patches(frame)
    new_red, new_skin, new_green, new_blue = patches(ColorGrade(reds=1)(frame))
    assert vividness(new_red) > vividness(red) + 0.15
    assert np.abs(new_skin - skin).max() < 0.03
    assert np.allclose([new_green, new_blue], [green, blue], atol=1e-3)


def test_auto_recovers_faded_picture():
    truth = to16(picture()).astype(float)
    out = ColorGrade(auto=1)(to16(FADED))
    assert np.abs(out - truth).mean() < 0.4 * np.abs(to16(FADED) - truth).mean()


def test_auto_removes_a_tint():
    tinted = picture() * [1.0, 0.88, 0.75]
    grey = ColorGrade(auto=1)(to16(tinted))[30, 60:120].astype(float)
    assert np.abs(grey / grey.mean(axis=1, keepdims=True) - 1).max() < 0.06


@pytest.mark.parametrize("frame", [np.zeros((90, 160, 3), np.uint16), np.full((90, 160, 3), 30000, np.uint16),
                                   np.full((90, 160, 3), 65535, np.uint16), np.full((4, 4, 3), 9000, np.uint16)])
def test_flat_frames_are_safe(frame):
    out = ColorGrade(auto=1, blacks=1, reds=1)(frame)
    assert np.abs(out.astype(int) - frame).max() < 800


def test_black_and_white_stays_neutral():
    grey = np.repeat(np.random.default_rng(0).random((100, 160, 1)), 3, axis=2)
    out = ColorGrade(auto=1, saturation=1, reds=1)(to16(grey)).astype(int)
    assert (out.max(axis=2) - out.min(axis=2)).max() < 700


def test_auto_does_not_pulse_and_resets_at_cuts():
    grade = ColorGrade(auto=1, fps=25)
    rng = np.random.default_rng(1)
    levels = [grade(to16((0.1 + rng.uniform(-0.03, 0.03)) + 0.7 * picture())).mean() for _ in range(30)]
    raw = [to16((0.1 + v) + 0.7 * picture()).mean() for v in (-0.03, 0.03)]
    assert np.abs(np.diff(levels)).max() < 1.6 * abs(raw[1] - raw[0])
    other = to16(0.05 + 0.4 * picture()[::-1, ::-1])
    assert np.array_equal(grade(other), ColorGrade(auto=1)(other))


def test_fade_to_black_stays_black():
    grade = ColorGrade(auto=1, blacks=1)
    levels = [grade(to16(picture() * k)).mean() for k in np.linspace(1, 0, 20)]
    assert levels[-1] < 200
    assert all(b <= a + 300 for a, b in zip(levels, levels[1:]))


@pytest.mark.parametrize("name,probe", [("brightness", lambda f: f.mean()), ("contrast", lambda f: f.std()),
                                        ("saturation", lambda f: np.ptp(f, axis=2).mean()),
                                        ("warmth", lambda f: f[..., 0].mean() - f[..., 2].mean())])
def test_manual_controls_go_both_ways(name, probe):
    frame = to16(0.1 + 0.7 * picture())
    low, middle, high = (probe(ColorGrade(**{name: v})(frame).astype(float)) for v in (-1, 0, 1))
    assert low < middle < high


@pytest.fixture
def faded(make):
    return make("faded.mkv", "-f", "lavfi", "-i", "testsrc2=s=640x480:r=25:d=1", "-vf",
                "format=gbrp,lutrgb=r='40+val*0.68':g='40+val*0.68':b='40+val*0.68'", "-c:v", "ffv1")


def test_analysis_and_export_of_faded_video(faded, tmp_path, decode):
    result = analyze(ffmpeg.probe(faded))
    assert "Greyed blacks" in result["findings"] and result["settings"]["auto_color"] > 0
    out = decode(process(faded, tmp_path / "o.mp4", Settings(blacks=1, **FAST)))
    assert len(out) == 25
    assert np.percentile(decode(faded)[12], 1) > 35
    assert np.percentile(out[12], 1) < 8


def test_preview_matches_export(faded, tmp_path, decode):
    settings = Settings(auto_color=1, warmth=0.3, **FAST)
    exported = decode(process(faded, tmp_path / "o.mp4", settings), bits=16)[12].astype(float)
    preview = preview_frame(ffmpeg.probe(faded), 12 / 25, settings)[1].astype(float)
    assert np.abs(exported - preview).mean() / 257 < 4


def test_hdr_is_refused_clearly(make, tmp_path):
    clip = make("hdr2.mkv", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=0.2,format=yuv420p10le", "-c:v", "ffv1",
                "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "smpte2084")
    with pytest.raises(SettingsError, match="HDR"):
        process(clip, tmp_path / "o.mp4", Settings(blacks=1, **FAST))


@pytest.mark.parametrize("bad", [{"warmth": -2}, {"blacks": -0.1}, {"contrast": float("nan")}])
def test_out_of_range(bad):
    with pytest.raises(SettingsError):
        Settings.parse(bad)
