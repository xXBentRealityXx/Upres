"""Multi-frame upscaling, new frames, stabilization and faces."""

import pickle
import sys
import types
from fractions import Fraction

import cv2
import numpy as np
import pytest
from conftest import video_state

from upres import engine, faces, ffmpeg, models, motion, stabilize, video_model
from upres.pipeline import Settings, SettingsError, preview_frame, process

FAST = {"codec": "h264", "quality": "smaller", "hardware": False}
COUNTER = "color=black:s=160x120:r=25,format=yuv444p,geq=lum='16+4*N':cb=128:cr=128"
rng = np.random.default_rng(0)


def picture(height, width, seed=0, soft=4):
    noise = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), soft), None, 20, 235, cv2.NORM_MINMAX)


def levels(frames):
    return [float(f[20:-20, 20:-20].mean()) * 219 / 255 / 4 for f in frames]


# --- multi-frame upscaling ---

def enlarge(network, frames):
    stream = network.stream()
    return [out for f in frames for out in stream.push(f)] + stream.flush()


def video(**kwargs):
    return video_model.VideoUpscaler(models.MODELS["video"], **{"scale": 4, "device": "cpu", **kwargs})


@pytest.mark.parametrize("count", [1, 9, 10, 15, 16, 31])
def test_video_model_returns_every_frame_in_order(count):
    frames = [np.full((40, 70, 3), 5 + 7 * i, np.uint8) for i in range(count)]
    out = enlarge(video(scale=2), frames)
    assert [o.shape for o in out] == [(80, 140, 3)] * count
    assert [round(float(o.mean())) for o in out] == [5 + 7 * i for i in range(count)]


@pytest.fixture
def lively(monkeypatch):
    """A network whose output depends on neighbouring pixels and frames."""
    state = video_state(random=0.12)
    monkeypatch.setattr(models, "read_checkpoint", lambda path: state)


def test_video_model_strips_do_not_show(lively):
    network, frames = video(), [picture(200, 90, i) for i in range(3)]
    whole = enlarge(network, frames)
    network.strip_pixels, network._shape = 1, None
    strips = enlarge(network, frames)
    assert network.rows == 32
    assert max(np.abs(a.astype(int) - b).max() for a, b in zip(whole, strips)) <= 1


def test_video_model_looks_at_other_frames_but_not_across_cuts(lively):
    a, b, other = picture(64, 96, 1), picture(64, 96, 1) // 2 + 60, picture(64, 96, 2)
    network = video()
    assert not np.array_equal(enlarge(network, [a, a])[0], enlarge(network, [a, b])[0])
    assert np.array_equal(enlarge(network, [a, other])[0], enlarge(network, [a])[0])
    assert np.array_equal(enlarge(network, [a, other])[1], enlarge(network, [other])[0])


def test_video_model_tiles_and_low_memory(monkeypatch):
    frames = [picture(300, 420, i) for i in range(12)]
    network = video()
    whole = enlarge(network, frames)
    real, seen = video_model.VideoUpscaler.run, []

    def limited(self, graph, output, **inputs):
        seen.append(self._shape)
        if self._shape[0] * self._shape[1] > 60_000:
            raise RuntimeError("Failed to allocate memory for requested buffer")
        return real(self, graph, output, **inputs)

    monkeypatch.setattr(video_model.VideoUpscaler, "run", limited)
    tiled = enlarge(network, frames)
    assert len(tiled) == 12 and seen[-1][0] * seen[-1][1] <= 60_000
    # At the outer edge the padding differs, so compare what lies inside it.
    inside = np.s_[16:-16, 16:-16]
    assert max(np.abs(a[inside].astype(int) - b[inside]).max() for a, b in zip(whole, tiled)) <= 2


@pytest.mark.parametrize("height,width,tiles", [(480, 720, 1), (720, 1280, 1), (1080, 1920, 2), (1920, 1080, 2),
                                                 (2160, 3840, 8), (100, 100, 1)])
def test_tiles_cover_the_picture_without_waste(height, width, tiles):
    budget, overlap = 1_200_000, video_model.TILE_OVERLAP
    rows, columns = video_model.arrange(height, width, budget, overlap)
    assert len(rows[0]) * len(columns[0]) == tiles
    assert rows[1] * columns[1] <= budget
    for (starts, size), length in ((rows, height), (columns, width)):
        assert starts[0] == 0 and starts[-1] + size >= length and size % 32 == 0
        assert all(a + size - b >= overlap for a, b in zip(starts, starts[1:]))
        assert len(starts) == 1 or starts[-1] + size == length
    if height * width > 1e6:
        assert tiles * rows[1] * columns[1] < 1.25 * height * width


def test_unused_networks_are_unloaded():
    import gc
    import weakref

    first = weakref.ref(engine.get_upscaler("video", scale=2, denoise=1, bits=8, device="cpu", tile=0))
    engine.get_upscaler("general", scale=2, denoise=1, bits=8, device="cpu", tile=0)
    gc.collect()
    assert first() is None


def test_video_model_in_the_pipeline(make, tmp_path, decode):
    # Repeated frames share one result, which must not change the count or order.
    clip = make("doubles.mkv", "-f", "lavfi", "-i", COUNTER.replace("4*N", "8*floor(N/2)"), "-t", "1.6", "-c:v", "ffv1")
    out = decode(process(clip, tmp_path / "o.mp4", Settings(model="video", size="2x", flicker=0, **FAST)))
    assert [round(v / 2) for v in levels(out)] == [i // 2 for i in range(40)]
    _, after = preview_frame(ffmpeg.probe(clip), 21 / 25, Settings(model="video", size="2x"))
    assert round(levels([after])[0] / 2) == 10


# --- frame rate ---

def test_target_rates():
    film = Fraction(24000, 1001)
    assert motion.target_rate(film, "60") == Fraction(60000, 1001)
    assert motion.target_rate(film, "25") == 25
    assert motion.target_rate(film, "2x") == 2 * film
    assert motion.target_rate(film, "source") == film


@pytest.mark.parametrize("wanted,count,expected", [
    ("50", 40, lambda i: min(i / 2, 19)), ("source", 20, lambda i: i),
    ("60", 48, None), ("120", 96, None)])
def test_new_frames_fall_between_the_real_ones(make, tmp_path, decode, wanted, count, expected):
    clip = make("rate.mkv", "-f", "lavfi", "-i", COUNTER, "-t", "0.8", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", fps=wanted, **FAST))
    values = levels(decode(out))
    assert len(values) == count
    assert all(b >= a - 0.1 for a, b in zip(values, values[1:]))
    if expected:
        assert np.allclose(values, [expected(i) for i in range(count)], atol=0.3)


def test_lower_rate_drops_frames(make, tmp_path, decode):
    clip = make("rate.mkv", "-f", "lavfi", "-i", COUNTER, "-t", "0.8", "-c:v", "ffv1")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", fps="24", slow=1, **FAST))
    assert len(decode(out)) == 20 or len(decode(out)) == 19


def test_frames_are_not_mixed_across_a_cut():
    a, b = picture(64, 96, 1), picture(64, 96, 2)
    retimer = motion.Retimer(Fraction(1, 4), motion.get_interpolator(8, "cpu"))
    out = [p for f in (a, a, b, b) for p, _ in retimer.push(f, f)] + [p for p, _ in retimer.flush()]
    assert len(out) == 16
    assert all(np.array_equal(p, a) or np.array_equal(p, b) for p in out)


def test_new_frames_at_a_larger_size_and_sixteen_bits():
    small = [picture(90, 160, 1), picture(90, 160, 1)]
    large = [np.full((360, 640, 3), v, np.uint16) for v in (10000, 20000)]
    out = motion.get_interpolator(16, "cpu")(*small, *large, 0.5)
    assert out.dtype == np.uint16 and out.shape == (360, 640, 3)
    assert np.abs(out.astype(int) - 15000).max() < 20


def test_slow_motion_stretches_sound_too(make, tmp_path, decode):
    clip = make("slow.mkv", "-f", "lavfi", "-i", COUNTER, "-f", "lavfi", "-i", "sine=440:r=48000", "-t", "0.8",
                "-c:v", "ffv1", "-c:a", "pcm_s16le")
    out = process(clip, tmp_path / "o.mp4", Settings(model="none", size="1x", slow=4, **FAST))
    info = ffmpeg.probe(str(out))
    assert info.fps == 25 and len(decode(out)) == 80
    raw, _ = ffmpeg.run(["-v", "error", "-i", str(out), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], binary=True)
    sound = np.frombuffer(raw, "<f4")
    assert abs(len(sound) / 8000 - 3.2) < 0.1
    pitch = np.argmax(np.abs(np.fft.rfft(sound[4000:20000]))) * 8000 / 16000
    assert abs(pitch - 440) < 5


def test_too_many_frames_per_second(make):
    clip = make("fast.mkv", "-f", "lavfi", "-i", "testsrc=s=160x120:r=100:d=0.2", "-c:v", "ffv1")
    with pytest.raises(SettingsError, match="240"):
        process(clip, "unused.mp4", Settings(model="none", fps="4x"))


# --- stabilization ---

def shaken(count, amount, pan=0.0):
    base = picture(500, 900, 5, soft=3)
    moves = rng.normal(0, amount, (count, 2)) + np.arange(count)[:, None] * [pan, 0]
    return [cv2.warpAffine(base, np.array([[1, 0, -x - 150], [0, 1, -y - 100]]), (480, 270), flags=cv2.INTER_CUBIC)
            for x, y in moves]


def grey(frames):
    return [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]


def jerk(frames):
    moves = np.array([stabilize.camera_motion(a, b)[:2] for a, b in zip(grey(frames), grey(frames[1:]))]) * 480
    return np.abs(np.diff(moves, axis=0)).mean(), moves[:, 0].mean()


def test_stabilizer_removes_shake_and_keeps_pans():
    frames = shaken(40, 3, pan=2.0)
    steady = stabilize.Stabilizer.measure(grey(frames), 25, 0.5)
    out = [steady(i, f) for i, f in enumerate(frames)]
    before, after = jerk(frames), jerk(out)
    assert after[0] < 0.1 * before[0]
    assert abs(after[1] / before[1] - 1) < 0.15
    # Nothing outside the original picture may show. Replicated edges would be flat streaks.
    assert min(float(np.abs(np.diff(f[:, :3].astype(int), axis=1)).mean()) for f in out) > 0.5


def test_stabilizer_leaves_tripod_shots_alone_and_restarts_at_cuts():
    still = [picture(270, 480, 1)] * 8
    steady = stabilize.Stabilizer.measure(grey(still + shaken(12, 3)), 25, 0.5)
    assert steady(3, still[0]) is still[0]
    assert steady(12, still[0]) is not still[0]


def test_stabilize_in_the_pipeline(make, tmp_path, decode):
    clip = make("shake.mkv", "-f", "lavfi", "-i", "testsrc2=s=400x260:r=25:d=1", "-vf",
                "crop=320:180:40+5*sin(n*2):40+5*cos(n*3)", "-c:v", "ffv1")
    settings = Settings(model="none", size="1x", stabilize=0.6, fps="2x", **FAST)
    assert len(decode(process(clip, tmp_path / "o.mp4", settings))) == 50
    before, after = preview_frame(ffmpeg.probe(clip), 0.5, settings)
    assert after.shape == before.shape and not np.array_equal(before, after)


# --- faces ---

class Painter:
    """Stands in for the face network: paints every face green."""
    finder = b""

    def __call__(self, face):
        return np.zeros_like(face) + np.array([0, 1, 0], np.float32) + (np.indices((512, 512)).sum(0) % 2 * .01)[..., None]


def with_faces(monkeypatch, *found):
    restorer = faces.FaceRestorer(1.0, Painter())
    results = iter(found)
    monkeypatch.setattr(restorer._finder, "_detect", lambda frame: next(results))
    return restorer


def test_alignment_undoes_any_turn_and_size():
    turned = faces._TEMPLATE @ np.array([[0.3, 0.1], [-0.1, 0.3]], np.float32) + (40, 70)
    matrix = faces.alignment(turned)
    assert np.allclose(turned @ matrix[:, :2].T + matrix[:, 2], faces._TEMPLATE, atol=1e-2)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_faces_change_only_where_they_are(monkeypatch, dtype):
    source = (picture(300, 400, soft=1) * np.float64(np.iinfo(dtype).max / 255)).astype(dtype)
    large = cv2.resize(source, (800, 600), interpolation=cv2.INTER_CUBIC)
    points = faces._TEMPLATE * 0.3 + (100, 80)                     # a face 154 pixels wide at (100, 80)
    out = with_faces(monkeypatch, [(points, 0.9)])(source, large.copy())
    changed = np.abs(out.astype(float) - large).max(axis=2) > np.iinfo(dtype).max * 0.02
    rows, columns = np.where(changed)
    assert 200 < columns.min() and columns.max() < 200 + 308 and 160 < rows.min() and rows.max() < 160 + 308
    assert changed.sum() > 5000


def test_faces_need_confidence_to_appear_but_not_to_stay(monkeypatch):
    points = faces._TEMPLATE * 0.3 + (50, 50)
    finder = with_faces(monkeypatch, [(points, 0.6)], [(points, 0.9)], [(points + 1, 0.6)], [], [(points, 0.6)])._finder
    assert [len(finder(None)) for _ in range(5)] == [0, 1, 1, 0, 0]


def test_tiny_and_huge_faces_are_left_alone(monkeypatch):
    source = picture(1200, 1200)
    for size in (0.05, 2.0):
        restorer = with_faces(monkeypatch, [(faces._TEMPLATE * size, 0.9)])
        assert restorer(source, source) is source


def test_faces_are_refused_for_hdr(make):
    clip = make("hdr.mkv", "-f", "lavfi", "-i", "gradients=s=320x180:r=25:d=0.2,format=yuv420p10le", "-c:v", "ffv1",
                "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc")
    with pytest.raises(SettingsError, match="Face restoration"):
        process(clip, "unused.mp4", Settings(model="none", faces=0.5))


# --- reading older checkpoints ---

@pytest.mark.parametrize("name", ["_rebuild_tensor_v2", "_rebuild_tensor"])     # the second one is from 2017
def test_older_checkpoint_format(tmp_path, monkeypatch, name):
    monkeypatch.undo()
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")

    class FloatStorage:
        def __init__(self, key, data):
            self.key, self.data = key, data

    def rebuild(*_args):
        raise AssertionError

    class Tensor:
        def __init__(self, storage, *shape):
            self.args = (storage, *shape)

        def __reduce__(self):
            return rebuild, self.args

    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    rebuild.__module__, rebuild.__qualname__, rebuild.__name__ = "torch._utils", name, name
    torch.FloatStorage, torch._utils = FloatStorage, utils
    setattr(utils, name, rebuild)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch._utils", utils)

    class Pickler(pickle.Pickler):
        def persistent_id(self, value):
            if isinstance(value, FloatStorage):
                return "storage", FloatStorage, value.key, "cpu", value.data.size, None
            return None

    storage = FloatStorage("7", np.arange(12, dtype=np.float32))
    path = tmp_path / "old.pth"
    with path.open("wb") as f:
        for header in (1, 2, {}):
            pickle.dump(header, f, 2)
        Pickler(f, 2).dump({"params": {"a": Tensor(storage, 0, (3, 4), (4, 1)), "b": Tensor(storage, 1, (2,), (4,))}})
        pickle.dump(["7"], f, 2)
        f.write((12).to_bytes(8, "little") + storage.data.tobytes())
    state = models.read_checkpoint(path)
    assert np.array_equal(state["a"], np.arange(12).reshape(3, 4)) and np.array_equal(state["b"], [1, 5])


def test_networks_are_reused():
    get = lambda **k: engine.get_upscaler("video", scale=2, denoise=1, bits=8, device="cpu", tile=0, **k)  # noqa: E731
    assert get() is get()
