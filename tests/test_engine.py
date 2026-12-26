import io
import pickle
import zipfile

import numpy as np
import pytest

from upres import engine, models
from upres.temporal import FlickerReducer, Grain, TemporalDenoiser, sharpen

rng = np.random.default_rng(0)


def upscaler(**kwargs):
    return engine.Upscaler(models.MODELS["general"], **{"scale": 4, "device": "cpu", **kwargs})


@pytest.mark.parametrize("size", [(1, 1), (37, 91), (128, 128), (200, 333)])
@pytest.mark.parametrize("scale", [1, 2, 4])
def test_tiles_reassemble_exactly(size, scale):
    frame = rng.integers(0, 256, (*size, 3), np.uint8)
    out = upscaler(scale=scale, tile=96)(frame)
    assert np.array_equal(out, frame.repeat(scale, 0).repeat(scale, 1))


def test_sixteen_bit():
    frame = rng.integers(0, 65536, (50, 60, 3), np.uint16)
    assert np.array_equal(upscaler(bits=16)(frame), frame.repeat(4, 0).repeat(4, 1))


def test_recovers_when_video_memory_runs_out(monkeypatch):
    real, limit = engine.Upscaler._run_tile, 100
    sizes = []

    def limited(self, tile):
        sizes.append(max(tile.shape))
        if max(tile.shape) > limit:
            raise RuntimeError("Failed to allocate memory for requested buffer")
        return real(self, tile)

    network = upscaler(tile=2048)
    monkeypatch.setattr(engine.Upscaler, "_run_tile", limited)
    frame = rng.integers(0, 256, (240, 320, 3), np.uint8)
    assert np.array_equal(network(frame), frame.repeat(4, 0).repeat(4, 1))
    assert max(sizes) > limit >= sizes[-1]


def test_falls_back_to_cpu_when_the_gpu_does_not_start(monkeypatch):
    monkeypatch.setattr(engine, "available_devices", lambda: [{"id": "cuda", "name": ""}, {"id": "cpu", "name": ""}])
    assert upscaler(device="auto").device == "cpu"
    with pytest.raises(engine.DeviceError):
        upscaler(device="cuda")


def test_half_precision_matches():
    ort = engine.ort
    state = models.read_checkpoint(None)
    frame = rng.integers(0, 65536, (1, 40, 40, 3), np.uint16)
    out = [models.from_bytes(ort.InferenceSession(models.build_onnx(state, half=half, bits=16), providers=["CPUExecutionProvider"])
           .run(None, {"frame": models.as_bytes(frame)})[0]).astype(int) for half in (False, True)]
    assert np.abs(out[0] - out[1]).max() < 40  # of 65535


def test_hostile_checkpoint_cannot_run_code(tmp_path, monkeypatch):
    monkeypatch.undo()  # use the real reader

    class Evil:
        def __reduce__(self):
            return print, ("pwned",)

    path = tmp_path / "evil.pth"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        models.read_checkpoint(path)


def test_corrupt_download_is_rejected(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv("UPRES_HOME", str(tmp_path))
    response = io.BytesIO(b"not the model")
    response.headers = {"Content-Length": "13"}
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: response)
    with pytest.raises(RuntimeError, match="corrupt"):
        models.fetch(models.MODELS["general"].weights)
    assert not list((tmp_path / "weights").iterdir())


def scene(count, noise=0.0):
    """A textured picture panning by 2 pixels per frame."""
    import cv2

    base = cv2.GaussianBlur(rng.integers(0, 256, (200, 400, 3), np.uint8), (0, 0), 3)
    base = cv2.normalize(base, None, 20, 235, cv2.NORM_MINMAX)
    clean = [base[20:180, 20 + 2 * i:260 + 2 * i] for i in range(count)]
    noisy = [np.clip(f + rng.normal(0, noise, f.shape), 0, 255).astype(np.uint8) for f in clean]
    return clean, noisy


def denoise(frames, strength):
    d = TemporalDenoiser(strength)
    out = [o for f in frames for o in d.push(f)] + d.flush()
    d.close()
    return out


def error(a, b):
    return np.mean([(x.astype(float) - y) ** 2 for x, y in zip(a, b)])


@pytest.mark.parametrize("count", [1, 2, 3, 12])
@pytest.mark.parametrize("strength", [0, 0.2, 0.6, 1])
def test_denoiser_returns_every_frame(count, strength):
    clean, _ = scene(count)
    out = denoise(clean, strength)
    assert len(out) == count
    assert error(out, clean) < 4


def test_denoiser_removes_noise_in_motion():
    clean, noisy = scene(10, noise=10)
    assert error(denoise(noisy, 0.6), clean) < 0.35 * error(noisy, clean)


def test_denoiser_does_not_mix_across_a_cut():
    dark, bright = np.full((64, 64, 3), 40, np.uint8), np.full((64, 64, 3), 200, np.uint8)
    frames = [dark] * 4 + [bright] * 4
    assert all(np.array_equal(a, b) for a, b in zip(denoise(frames, 1), frames))


def test_flicker_reducer_steadies_static_scene_but_respects_cuts():
    source = scene(1)[0][0]
    outputs = [np.clip(source.astype(int) + rng.integers(-12, 13, source.shape), 0, 255).astype(np.uint8) for _ in range(8)]
    reducer = FlickerReducer(0.8)
    steady = [reducer(source, o) for o in outputs]
    change = lambda frames: np.mean([np.abs(a.astype(int) - b).mean() for a, b in zip(frames[3:], frames[4:])])  # noqa: E731
    assert change(steady) < 0.6 * change(outputs)
    other = 255 - source
    assert np.array_equal(reducer(other, other), other)


@pytest.mark.parametrize("dtype,peak", [(np.uint8, 255), (np.uint16, 65535)])
def test_finishing_touches_keep_level_and_type(dtype, peak):
    flat = np.full((90, 160, 3), peak // 2, dtype)
    assert np.array_equal(sharpen(flat, 1), flat)
    grainy = Grain(1, 160, 90)(flat)
    assert grainy.dtype == dtype
    assert 0.01 < grainy.std() / peak < 0.04
    assert abs(grainy.mean() / peak - 0.5) < 0.005
