"""Choosing between CUDA and TensorRT, with stand-ins for both because the tests have no NVIDIA card."""

import json
import pickle
import subprocess
import time
import types

import numpy as np
import pytest

from upres import engine, faster, models


class Session:
    """A CPU session that is slowed down, alters its result, or fails."""

    def __init__(self, real, delay=0.0, change=None, error=None, runs_on="TensorRT"):
        self.runs_on = runs_on
        self._real, self.delay, self.change, self.error = real, delay, change, error

    def get_provider_graph_assignment_info(self):
        return [types.SimpleNamespace(ep_name=self.runs_on)]

    def __getattr__(self, name):
        return getattr(self._real, name)

    def _before(self):
        if self.error:
            raise RuntimeError(self.error)
        time.sleep(self.delay)

    def run(self, names, inputs):
        self._before()
        return self._real.run(names, inputs)

    def run_with_iobinding(self, binding):
        self._before()
        self._real.run_with_iobinding(binding)
        if self.change:
            self.change(binding)


@pytest.fixture
def card(monkeypatch, tmp_path):
    """An "NVIDIA card" whose two ways of running a network can be set up by each test."""
    real, ways, opened = engine._open_session, {"cuda": {"delay": 0.06}, "tensorrt": {}}, []

    def start(onnx, device, save_memory, first, sizes):
        kind = "tensorrt" if first else "cuda"
        opened.append(kind)
        if ways[kind].get("refuses"):
            raise RuntimeError("cannot load")
        return Session(real(onnx, "cpu", save_memory, [], sizes), **ways[kind])

    monkeypatch.setenv("UPRES_HOME", str(tmp_path))
    monkeypatch.setattr(engine, "_open_session", start)
    monkeypatch.setattr(engine, "available_devices", lambda: [{"id": "cuda", "name": ""}])
    monkeypatch.setattr(faster, "_trial", lambda graph: faster._compare(
        lambda first: start(graph.onnx, "cuda", graph.save_memory, first, graph.sizes)))
    monkeypatch.setattr(faster, "provider", lambda: ("TensorRT", "1"))
    monkeypatch.setattr(faster, "PLACE", "cpu")
    monkeypatch.setattr(faster, "SMALLEST", 10_000)
    monkeypatch.setattr(faster, "used", {})
    ways["opened"] = opened
    return ways


frame = np.random.default_rng(0).integers(0, 256, (150, 200, 3), np.uint8)


def upscale():
    network = engine.Upscaler(models.MODELS["general"], scale=2, device="cuda")
    out = network(frame)
    assert np.array_equal(out, frame.repeat(2, 0).repeat(2, 1))
    return next(iter(faster.used.values()))


def test_the_faster_way_is_kept_and_remembered(card):
    assert upscale() == "tensorrt"
    assert "x as fast" in faster.describe(next(iter(faster.used)))
    card["opened"].clear()
    assert upscale() == "tensorrt"
    assert card["opened"] == ["cuda", "tensorrt"]   # the small first try, then no more testing


@pytest.mark.parametrize("trouble, reason", [
    ({"delay": 0.1}, "not faster"), ({"refuses": True}, "cannot load"), ({"error": "driver trouble"}, "driver trouble"),
    ({"runs_on": "CUDAExecutionProvider"}, "does not support")])
def test_cuda_stays_when_tensorrt_is_slower_or_fails(card, trouble, reason):
    card["tensorrt"] = trouble
    assert upscale() == "cuda"
    assert reason in faster.describe(next(iter(faster.used)))
    card["opened"].clear()
    assert upscale() == "cuda" and "tensorrt" not in card["opened"]


def test_a_different_picture_is_not_accepted(card, monkeypatch):
    real = faster._measure
    monkeypatch.setattr(faster, "_measure", lambda s, *a: (lambda r, t: (np.roll(r, 3, 2) if s.delay == 0 else r, t))(*real(s, *a)))
    assert upscale() == "cuda"
    assert "different" in faster.describe(next(iter(faster.used)))


def test_a_crash_during_the_test_is_not_repeated_forever(card, monkeypatch):
    def crash(*_):
        raise KeyboardInterrupt   # stands for the program disappearing

    real = faster._measure
    monkeypatch.setattr(faster, "_measure", lambda s, *a: crash() if s.delay == 0 else real(s, *a))
    for _ in range(faster.ATTEMPTS):
        with pytest.raises(KeyboardInterrupt):
            upscale()
    assert upscale() == "cuda"


def test_a_later_failure_falls_back_in_the_middle_of_a_video(card):
    network = engine.Upscaler(models.MODELS["general"], scale=2, device="cuda")
    good = network(frame)
    next(iter(network._sessions.values())).error = "device lost"
    assert np.array_equal(network(frame), good)
    assert list(faster.used.values()) == ["cuda"]
    assert upscale() == "cuda"


def test_tiny_pictures_are_not_tested(card, monkeypatch):
    monkeypatch.setattr(faster, "SMALLEST", 10**9)
    assert engine.Upscaler(models.MODELS["general"], scale=2, device="cuda")(frame).shape == (300, 400, 3)
    assert not faster.used and "tensorrt" not in card["opened"]


def test_damaged_records_are_ignored(card, tmp_path):
    (tmp_path / "tensorrt.json").write_text("{oops")
    assert upscale() == "tensorrt"


def test_a_crash_after_the_test_is_not_repeated(card, monkeypatch):
    """TensorRT won, but then takes the whole program down."""
    monkeypatch.setattr(faster, "_trial", lambda _: {"best": "tensorrt", "cuda": 2, "tensorrt": 1})

    def crash(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(faster, "_measure", crash)
    with pytest.raises(KeyboardInterrupt):
        upscale()
    assert upscale() == "cuda"
    assert "stopped the program" in faster.describe(next(iter(faster.used)))


@pytest.mark.parametrize("does, reason", [
    ("import os; os.abort()", "crashed with code"), ("import time; time.sleep(60)", "too long"),
    ("import json, pathlib; pathlib.Path(task).with_name('result').write_text(json.dumps({'best': 'cuda', 'why': 'fine'}))", "fine")])
def test_the_trial_survives_a_crash_in_its_own_process(monkeypatch, does, reason):
    real = subprocess.run

    def run(command, **options):
        command[5] = "import sys; task = sys.argv[2]; " + does
        return real(command, **options)

    monkeypatch.setattr(faster, "PATIENCE", 3)
    monkeypatch.setattr(faster.subprocess, "run", run)
    assert reason in faster._trial(faster.Graph(b"x"))["why"]


def test_the_trial_process_finds_the_program():
    assert faster._trial(faster.Graph(b"x")) == {"why": "TensorRT did not start"}   # there is no NVIDIA card here


def test_16_bit_colors_survive_the_trip():
    frame16 = np.random.default_rng(1).integers(0, 65536, (1, 5, 7, 3), np.uint16)
    assert models.as_bytes(frame16).shape == (1, 5, 7, 6)
    assert np.array_equal(models.from_bytes(models.as_bytes(frame16)), frame16)
    near = frame16.clip(300, 65000) // 256 * 256
    assert faster.matches(models.as_bytes(near), models.as_bytes(near - 1))   # one step apart, though the bytes differ a lot


def test_every_graph_has_inputs_and_outputs_that_tensorrt_accepts(monkeypatch):
    """TensorRT refuses a whole graph for one input or output of another type, such as 16-bit integers."""
    onnx = pytest.importorskip("onnx")
    accepted = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.UINT8, onnx.TensorProto.INT64}
    seen = {}

    def look(graph, *_a, **options):
        model = onnx.load_from_string(graph)
        seen[options["name"]] = {v.type.tensor_type.elem_type for v in (*model.graph.input, *model.graph.output)}
        return real(graph, *_a, **options)

    from upres import motion, video_model
    real = engine.open_session
    for module in (engine, motion, video_model):
        monkeypatch.setattr(module, "open_session", look)
    for bits in (8, 16):
        engine.Upscaler(models.MODELS["general"], scale=2, bits=bits, device="cpu")
        video_model.VideoUpscaler(models.MODELS["video"], scale=2, bits=bits, device="cpu")
        motion.Interpolator(bits=bits, device="cpu")
    assert len(seen) == 2 * (1 + 5 + 1)
    assert all(kinds <= accepted for kinds in seen.values()), seen


def test_the_work_of_the_trial_process(card, tmp_path, monkeypatch):
    task = tmp_path / "task"
    state = models.read_checkpoint(None)
    graph = faster.Graph(models.build_onnx(state, half=False, bits=16, shrink=2), False, {"height": 150, "width": 200})
    task.write_bytes(pickle.dumps(graph))
    faster._try_out(str(task))
    found = json.loads((tmp_path / "result").read_text())
    assert found["best"] == "tensorrt" and found["tensorrt"] < found["cuda"]
