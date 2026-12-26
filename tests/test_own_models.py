"""Models that the user adds."""

import io
import json
import pickle
import zipfile

import numpy as np
import onnxruntime as ort
import pytest

from test_server import SETTINGS, call, clip, wait  # noqa: F401  (fixtures)
from upres import components, models, own_models
from upres.own_models import ModelError

RNG = np.random.default_rng(5)


def layer(state, key, out, into, size=3, zero=False, **names):
    state[key + ".weight"] = (RNG.normal(0, 0 if zero else 0.02, (out, into, size, size))).astype(np.float32)
    state[key + ".bias"] = np.zeros(out, np.float32)


def passing(state, key):
    """Let the picture through a layer unchanged, in its first three channels."""
    for c in range(3):
        state[key + ".weight"][c, c, 1, 1] += 1


def esrgan(ups, names="new", into=3, width=6, blocks=1):
    """An ESRGAN that returns the picture, larger."""
    first, trunk, up, hr, last = {"new": ("conv_first", "conv_body", "conv_up{}", "conv_hr", "conv_last"),
                                  "middle": ("conv_first", "trunk_conv", "upconv{}", "HRconv", "conv_last"),
                                  "old": ("model.0", f"model.1.sub.{blocks}", "model.{}", f"model.{2 + 3 * ups}", f"model.{4 + 3 * ups}")}[names]
    inner = {"new": "body.{}.rdb{}.conv{}", "middle": "RRDB_trunk.{}.RDB{}.conv{}", "old": "model.1.sub.{}.RDB{}.conv{}.0"}[names]
    state = {}
    layer(state, first, width, into, zero=into > 3)
    for b in range(blocks):
        for r in (1, 2, 3):
            for c in range(1, 6):
                layer(state, inner.format(b, r, c), 4 if c < 5 else width, width + (c - 1) * 4)
    layer(state, trunk, width, width, zero=True)
    ups_named = [up.format(i if names != "old" else 3 * i) for i in range(1, ups + 1)]
    for key in (*ups_named, hr):
        layer(state, key, width, width)
        passing(state, key)
    layer(state, last, 3, width)
    if into == 3:
        passing(state, first)
    else:   # the average of the pixels that share a place
        for c in range(3):
            state[first + ".weight"][c, c * into // 3:(c + 1) * into // 3, 1, 1] += 3 / into
    passing(state, last)
    return state


def compact(scale, width=6):
    state = {}
    layer(state, "body.0", width, 3)
    state["body.1.weight"] = np.full(width, 0.1, np.float32)
    layer(state, "body.2", 3 * scale ** 2, width)
    return state


def span(scale, width=5):
    state = {}

    def three(key, into):
        layer(state, key + ".sk", width, into, 1)
        layer(state, key + ".conv.0", 2 * into, into, 1)
        layer(state, key + ".conv.1", 2 * width, 2 * into)
        layer(state, key + ".conv.2", width, 2 * width, 1)
        layer(state, key + ".eval_conv", width, into)
    three("conv_1", 3)
    three("conv_2", width)
    for b in range(1, 7):
        for c in (1, 2, 3):
            three(f"block_{b}.c{c}_r", width)
    layer(state, "conv_cat", width, 4 * width, 1, zero=True)
    layer(state, "upsampler.0", 3 * scale ** 2, width, zero=True)
    # The picture goes through the first of the joined branches, and its colors are restored at the end.
    state["conv_1.sk.weight"][:] = 0
    for c in range(3):
        state["conv_1.sk.weight"][c, c] = 1
        state["conv_cat.weight"][c, c] = 1
        state["upsampler.0.weight"][c * scale ** 2:(c + 1) * scale ** 2, c, 1, 1] = 1 / 255
        state["upsampler.0.bias"][c * scale ** 2:(c + 1) * scale ** 2] = (0.4488, 0.4371, 0.4040)[c]
    return state


def safetensors(path, state, kind="F32"):
    header, body = {"__metadata__": {"format": "pt"}}, b""
    for k, v in state.items():
        raw = v.astype({"F32": "<f4", "F16": "<f2"}[kind]).tobytes()
        header[k] = {"dtype": kind, "shape": list(v.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    text = json.dumps(header).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text + body)
    return path


@pytest.mark.parametrize("state, family, scale", [
    (esrgan(0, "old"), "ESRGAN", 1), (esrgan(1, "old"), "ESRGAN", 2), (esrgan(2, "old", blocks=2), "ESRGAN", 4),
    (esrgan(3, "old"), "ESRGAN", 8), (esrgan(2, "middle"), "ESRGAN", 4), (esrgan(2, "new"), "ESRGAN", 4),
    (esrgan(2, "new", into=12), "ESRGAN", 2), (esrgan(2, "new", into=48), "ESRGAN", 1),
    (compact(1), "Compact", 1), (compact(2), "Compact", 2), (compact(4), "Compact", 4), (span(2), "SPAN", 2), (span(4), "SPAN", 4)])
def test_every_kind_is_recognised_and_works(tmp_path, state, family, scale):
    model = own_models.add(safetensors(tmp_path / "4x My: Model?.safetensors", state))
    assert (model.scale, model.own, model.name) == (scale, True, "4x My Model") and family in model.summary
    assert models.find(model.id) == model and model.id not in models.MODELS
    for shrink in {1, scale}:
        graph = models.load_model(model, denoise=1, half=False, bits=16, shrink=shrink)
        out = ort.InferenceSession(graph).run(None, {"frame": np.full((1, 32, 48, 6), 100, np.uint8)})[0]
        assert out.shape == (1, 32 * scale // shrink, 48 * scale // shrink, 6)


def test_merged_span_layers_equal_the_original_ones():
    """What the network computes in three steps while it is trained, by hand for one place in the picture."""
    state = {}
    layer(state, "a.sk", 4, 3, 1)
    layer(state, "a.conv.0", 6, 3, 1)
    layer(state, "a.conv.1", 8, 6)
    layer(state, "a.conv.2", 4, 8, 1)
    state = {k: RNG.normal(0, 1, v.shape).astype(np.float32) for k, v in state.items()}
    weight, bias = own_models._merged(state, "a")
    x = RNG.normal(0, 1, (3, 3, 3))
    step = np.einsum("ij,jyx->iyx", state["a.conv.0.weight"][..., 0, 0], x) + state["a.conv.0.bias"][:, None, None]
    step = np.einsum("ijyx,jyx->i", state["a.conv.1.weight"], step) + state["a.conv.1.bias"]
    step = state["a.conv.2.weight"][..., 0, 0] @ step + state["a.conv.2.bias"]
    step += state["a.sk.weight"][..., 0, 0] @ x[:, 1, 1] + state["a.sk.bias"]
    assert np.allclose(np.einsum("ijyx,jyx->i", weight, x) + bias, step, atol=1e-4)


def changed(state, **changes):
    return {**state, **changes}


@pytest.mark.parametrize("state, message", [
    ({}, "not supported"), ({"conv_first.weight": np.zeros((4, 3, 3, 3))}, "not supported"),
    (changed(esrgan(2), **{"extra.weight": np.zeros(3)}), "not supported"),
    (changed(esrgan(1, "old"), **{"model.1.sub.0.RDB1.conv1x1.weight": np.zeros((4, 6, 1, 1))}), "not supported"),
    (esrgan(2, into=4), "transparency"), (changed(compact(2), **{"body.0.weight": np.zeros((6, 1, 3, 3))}), "one color channel"),
    (changed(compact(2), **{"body.2.weight": np.zeros((13, 6, 3, 3))}), "not supported"),
    (changed(compact(2), **{"body.0.bias": np.full(6, np.nan)}), "damaged"),
    (changed(esrgan(1), **{"conv_last.weight": np.zeros((3, 6, 3, 3))}), "does not return"),
])
def test_what_cannot_work_is_refused(tmp_path, state, message):
    with pytest.raises(ModelError, match=message):
        own_models.add(safetensors(tmp_path / "a.safetensors", state))
    assert not own_models.everything() and not list((components.data_dir() / "models").iterdir())


def test_files_that_are_something_else(tmp_path, monkeypatch):
    real_reader(monkeypatch)
    for name, content in (("a.pth", b""), ("b.pth", b"PK\3\4 nothing"), ("c.safetensors", b"\xff" * 40), ("d.safetensors", b""),
                          ("e.pth", b"<!DOCTYPE html>")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ModelError, match="could not be read"):
            own_models.add(tmp_path / name)
    (tmp_path / "a.zip").write_bytes(b"")
    with pytest.raises(ModelError, match="ending in"):
        own_models.add(tmp_path / "a.zip")


def real_reader(monkeypatch):
    """Undo the shortcut that the other tests use for reading weights."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("upres.models_fresh", models.__file__)
    fresh = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["upres.models_fresh"] = fresh
    spec.loader.exec_module(fresh)
    monkeypatch.setattr(models, "read_checkpoint", fresh.read_checkpoint)


class _Evil:
    def __reduce__(self):
        import os
        return os.mkdir, (str(_Evil.target),)


def checkpoint(path, content, storages=None):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x/data.pkl", content)
        for key, raw in (storages or {}).items():
            archive.writestr(f"x/data/{key}", raw)
    return path


def test_files_cannot_run_programs(tmp_path, monkeypatch):
    real_reader(monkeypatch)
    _Evil.target = tmp_path / "made"
    with pytest.raises(ModelError):
        own_models.add(checkpoint(tmp_path / "a.pth", pickle.dumps({"params": {"a": _Evil()}})))
    assert not _Evil.target.exists()


class _Typed(pickle.Pickler):
    """Writes tensors the way PyTorch does, with sizes of our choice."""

    def persistent_id(self, obj):
        return obj.pid if isinstance(obj, _Storage) else None


class _Storage:
    def __init__(self, pid):
        self.pid = pid


def test_sizes_that_lie_are_refused(tmp_path, monkeypatch):
    real_reader(monkeypatch)
    import sys
    import types
    fake = types.ModuleType("torch")
    fake.FloatStorage = type("FloatStorage", (), {"__module__": "torch"})
    utils = types.ModuleType("torch._utils")

    def _rebuild_tensor_v2(*_):
        pass
    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(sys.modules, "torch._utils", utils)

    def write(size, stride, offset=0):
        class T:
            def __reduce__(self):
                return _rebuild_tensor_v2, (_Storage(("storage", fake.FloatStorage, "0", "cpu", 4)), offset, size, stride, False, {})
        out = io.BytesIO()
        _Typed(out, 2).dump({"params": {"a": T()}})
        return checkpoint(tmp_path / "a.pth", out.getvalue(), {"0": np.arange(4, dtype=np.float32).tobytes()})

    assert models.read_checkpoint(write((2, 2), (2, 1)))["a"].tolist() == [[0, 1], [2, 3]]
    for lie in (((3, 2), (2, 1)), ((2,), (100000,)), ((1,), (1,), 9), ((2,), (-1,), 1), ((1,), (1,), -5), ((10 ** 9, 10 ** 9), (0, 0))):
        with pytest.raises(pickle.UnpicklingError):
            models.read_checkpoint(write(*lie))


def test_names(tmp_path):
    first = own_models.add(safetensors(tmp_path / "A.safetensors", compact(2)))
    assert own_models.add(tmp_path / "A.safetensors") == first                     # the same file again
    second = own_models.add(safetensors(tmp_path / "a.safetensors", compact(2)))    # another one of that name
    assert second.name == "a (2)" and len(own_models.everything()) == 2
    assert own_models.add(safetensors(tmp_path / "General.safetensors", compact(2))).name == "General (2)"
    assert own_models.add(safetensors(tmp_path / "nul.safetensors", compact(2))).name == "nul model"
    own_models.remove(first.id)
    with pytest.raises(ValueError, match="no longer there"):
        models.find(first.id)


def test_adding_using_and_removing_in_the_program(call, clip, tmp_path):  # noqa: F811
    raw = safetensors(tmp_path / "m.safetensors", span(2)).read_bytes()
    status, answer = call("/api/models/add?name=..%2FTape%20fix.safetensors", raw=raw)
    assert status == 200 and answer["added"] == "own:Tape fix" and answer["models"][-1]["own"]
    assert not list(call.app.scratch.iterdir())
    assert call("/api/models/add?name=x.safetensors", raw=b"junk")[1]["error"].startswith("This file could not be read")
    id_ = call("/api/open", {"path": clip})[1]["id"]
    chosen = {**SETTINGS, "model": answer["added"], "end": 0.4}
    asked = call("/api/compare", {"id": id_, "settings": chosen, "time": 1, "models": ["general", answer["added"]]})[1]
    shown = wait(lambda: (p := call("/api/preview/" + asked["id"])[1])["state"] != "running" and p)
    assert shown["state"] == "done" and not any(m["error"] for m in shown["models"])
    call("/api/jobs/pause", {})
    call("/api/jobs", {"id": id_, "settings": chosen, "folder": str(tmp_path)})
    assert call("/api/models/remove", {"id": answer["added"]})[0] == 400 or call.app.jobs["x"]
    call("/api/jobs/resume", {})
    wait(lambda: call("/api/jobs")[1][0]["state"] == "done")
    assert len(call("/api/models/remove", {"id": answer["added"]})[1]["models"]) == len(models.MODELS)
    assert call("/api/jobs", {"id": id_, "settings": chosen, "folder": str(tmp_path)})[0] == 400
