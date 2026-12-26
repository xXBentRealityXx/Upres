"""Runs the AI networks: device selection, tiling, and out-of-memory recovery."""

from __future__ import annotations

import collections
import functools
import importlib.util
import math
import os
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import components, faster, models

# Reflected/overlapping border given to every tile so that seams are invisible.
OVERLAP = 16

_DEVICES = [  # provider, id, label; in order of preference
    ("CUDAExecutionProvider", "cuda", "NVIDIA GPU (CUDA)"),
    ("DmlExecutionProvider", "directml", "GPU (DirectML)"),
    ("CoreMLExecutionProvider", "coreml", "Apple GPU (Core ML)"),
    ("CPUExecutionProvider", "cpu", "CPU"),
]


def _import_runtime():
    """Import ONNX Runtime, making the CUDA libraries installed next to it visible first."""
    components.activate()
    if sys.platform == "win32" and (found := importlib.util.find_spec("onnxruntime")):
        site = Path(found.origin).resolve().parent.parent
        folders = [*site.glob("nvidia/cu*/bin/x86_64"), *site.glob("nvidia/*/bin")]
        for folder in folders:
            if any(folder.glob("*.dll")):
                os.add_dll_directory(str(folder))
                os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    return ort


ort = _import_runtime()


@functools.lru_cache
def _test_devices() -> tuple[list[dict], str]:
    """Run a tiny network on every device this build of ONNX Runtime knows about.

    Being listed only means support was compiled in. An old driver or missing library shows
    up when a session is created, and ONNX Runtime then quietly uses the CPU instead.
    """
    from onnx import TensorProto, helper, numpy_helper

    kernel = numpy_helper.from_array(np.ones((8, 3, 3, 3), np.float32), "k")
    graph = helper.make_graph([helper.make_node("Conv", ["x", "k"], ["y"], pads=[1, 1, 1, 1])], "probe",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 32, 32])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 32, 32])], [kernel])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    present, working, problem = ort.get_available_providers(), [], ""
    for provider, id_, name in _DEVICES:
        if provider not in present:
            continue
        try:
            options = ort.SessionOptions()
            options.log_severity_level = 4
            if id_ == "directml":
                options.enable_mem_pattern = False
            session = ort.InferenceSession(model.SerializeToString(), options, providers=[_provider(id_)])
            if session.get_providers()[0] != provider:
                raise DeviceError("it could not be started")
            session.run(None, {"x": np.zeros((1, 3, 32, 32), np.float32)})
            working.append({"id": id_, "name": name})
        except Exception as e:  # ONNX Runtime raises many unrelated exception types
            hint = " Update the NVIDIA driver to version 580 or newer." if id_ == "cuda" else ""
            problem = problem or f"{name} is not working: {str(e).splitlines()[0][:200]}.{hint}"
    return working, problem


def available_devices() -> list[dict]:
    """Devices that have been proven to work, best first."""
    return _test_devices()[0]


def device_problem() -> str:
    """Why a GPU that should be usable is not, or an empty string."""
    return _test_devices()[1]


def _provider(device: str):
    provider = next(p for p, id_, _ in _DEVICES if id_ == device)
    options = {
        "cuda": {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"},
        "coreml": {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL", "RequireStaticInputShapes": "1"},
    }.get(device, {})
    return provider, options


opening_seconds = 0.0   # spent on loading graphs so far, which measurements of speed leave out


def open_session(onnx: bytes, device: str, save_memory: bool = False, *, name: str = "", pixels: int = 0,
                 progress: Callable[[str], None] | None = None, **sizes: int):
    """Load a graph on a device, and fail rather than silently use the CPU instead.

    NVIDIA cards may run graphs that have a ``name`` with TensorRT, if they work on enough ``pixels``.
    """
    global opening_seconds
    began = time.perf_counter()
    try:
        if device == "cuda":
            return faster.open_best(name, pixels, faster.Graph(onnx, save_memory, sizes), _open_session, progress)
        return _open_session(onnx, device, save_memory, [], sizes)
    finally:
        opening_seconds += time.perf_counter() - began


def _open_session(onnx: bytes, device: str, save_memory: bool, first: list, sizes: dict[str, int]):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    # Fixed shapes let every backend plan memory once and are mandatory for Core ML.
    for name, size in sizes.items():
        options.add_free_dimension_override_by_name(name, size)
    # Memory patterns are a little faster, but hold on to what the first run used as well.
    if save_memory or device == "directml":
        options.enable_mem_pattern = False
    if first:
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    provider, provider_options = _provider(device)
    providers = first + [(provider, provider_options)] + (["CPUExecutionProvider"] if device != "cpu" else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # about TensorRT not being built in
        session = ort.InferenceSession(onnx, options, providers=providers)
    if provider not in session.get_providers()[:len(first) + 1]:
        raise DeviceError(f"{provider} failed to start")
    return session


def out_of_memory(error: Exception) -> bool:
    message = str(error).lower()
    return any(s in message for s in ("failed to allocate", "out of memory", "887a0005", "8007000e", "alloc_failed"))


def first_working(device: str, start: Callable[[str], object]):
    """Call ``start`` with each suitable device until one works; returns its result."""
    working = [d["id"] for d in available_devices()]
    if device != "auto" and device not in working:
        raise DeviceError(f"The device '{device}' is not available on this computer")
    errors = []
    for candidate in working if device == "auto" else [device]:
        try:
            return start(candidate)
        except Exception as e:  # ONNX Runtime raises many unrelated exception types
            errors.append(f"{candidate}: {e}")
    raise DeviceError("; ".join(errors))


def tile_layout(length: int, limit: int, multiple: int) -> tuple[int, int]:
    """Split ``length`` pixels into equal tiles; returns (count, core size)."""
    usable = max(limit - 2 * OVERLAP, multiple)
    count = math.ceil(length / usable)
    core = math.ceil(length / count / multiple) * multiple
    return count, core


class DeviceError(RuntimeError):
    pass


class Upscaler:
    """One network, loaded on one device, producing output at a fixed integer scale."""

    def __init__(self, model: models.Model, *, scale: int, denoise: float = 1.0, bits: int = 8,
                 device: str = "auto", tile: int = 0,
                 progress: Callable[[str], None] | None = None):
        if model.scale % scale:
            raise ValueError(f"{model.name} cannot produce {scale}x output")
        self.model, self.scale, self.bits = model, scale, bits
        # Another model may get the name of one that was removed.
        self._version = f" {model.weights.sha256[:8]}" if model.own else ""
        self._lock = threading.Lock()
        self._sessions: collections.OrderedDict[tuple[int, int], object] = collections.OrderedDict()
        self._progress = progress
        first_working(device, lambda candidate: self._open(candidate, denoise, tile, progress))

    def _open(self, device, denoise, tile, progress):
        self.device = device
        self.half = device != "cpu"
        if tile:
            self.tile = max(tile, 64)
        elif device == "cpu":
            self.tile = 256
        else:
            self.tile = 640 if self.model.heavy else 2048
        self._onnx = models.load_model(self.model, denoise=denoise, half=self.half, bits=self.bits,
                                       shrink=self.model.scale // self.scale, progress=progress)
        # Prove the device works before committing to it.
        self._sessions.clear()
        self._run_tile(np.zeros((64, 64, 3), np.uint8 if self.bits == 8 else np.uint16))

    def _session(self, height: int, width: int):
        key = (height, width)
        if key not in self._sessions:
            session = open_session(self._onnx, self.device, name=f"{self.model.id}{self._version} {self.scale}x {self.bits}-bit",
                                   pixels=height * width, progress=self._progress, height=height, width=width)
            self._sessions.clear()  # one shape at a time keeps video memory use predictable
            self._sessions[key] = session
        return self._sessions[key]

    def _run_tile(self, tile: np.ndarray) -> np.ndarray:
        session = self._session(*tile.shape[:2])
        return models.from_bytes(session.run(None, {"frame": models.as_bytes(tile[None])})[0][0])

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        with self._lock:
            while True:
                try:
                    return self._upscale(frame)
                except Exception as e:  # ONNX Runtime raises many unrelated exception types
                    if not out_of_memory(e) and faster.distrust(e):
                        self._sessions.clear()
                        continue
                    if not out_of_memory(e) or self.tile <= 128:
                        raise
                    self._sessions.clear()
                    self.tile = min(self.tile, max(frame.shape[:2]) + 2 * OVERLAP) // 2
                    if self._progress:
                        self._progress(f"Low on video memory, using {self.tile} px tiles")

    def stream(self) -> "FrameByFrame":
        return FrameByFrame(self)

    def _upscale(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        rows, tile_h = tile_layout(height, self.tile, 4)
        cols, tile_w = tile_layout(width, self.tile, 4)
        padded = cv2.copyMakeBorder(frame, OVERLAP, rows * tile_h - height + OVERLAP,
                                    OVERLAP, cols * tile_w - width + OVERLAP, cv2.BORDER_REFLECT_101)
        s = self.scale
        out = np.empty((height * s, width * s, 3), frame.dtype)
        for row in range(rows):
            for col in range(cols):
                y, x = row * tile_h, col * tile_w
                tile = padded[y:y + tile_h + 2 * OVERLAP, x:x + tile_w + 2 * OVERLAP]
                result = self._run_tile(np.ascontiguousarray(tile))
                h, w = min(tile_h, height - y), min(tile_w, width - x)
                o = OVERLAP * s
                out[y * s:(y + h) * s, x * s:(x + w) * s] = result[o:o + h * s, o:o + w * s]
        return out


class FrameByFrame:
    """Gives single-picture networks the interface of those that work on several frames."""

    context = 0   # neighbours needed on each side for full quality

    def __init__(self, network: Upscaler):
        self._network = network

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        """Add the next frame; returns the results that are ready, in order."""
        return [self._network(frame)]

    def flush(self) -> list[np.ndarray]:
        return []


_cache: collections.OrderedDict[tuple, object] = collections.OrderedDict()
_cache_lock = threading.Lock()


def reuse(key: tuple, build: Callable[[], object], keep: int = 2):
    """Return a loaded network, keeping recent ones of each kind so repeated previews are instant."""
    with _cache_lock:
        if key not in _cache:
            same = [k for k in _cache if k[0] == key[0]]
            for old in same[:max(0, len(same) - keep + 1)]:
                del _cache[old]
            _cache[key] = build()
        _cache.move_to_end(key)
        return _cache[key]


def graphics_memory() -> tuple[float, float] | None:
    """Gigabytes of memory in use and in total on the first NVIDIA card, by all programs."""
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10, check=True, **components.NO_WINDOW).stdout
        used, total = found.splitlines()[0].split(",")
        return int(used) / 1024, int(total) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def forget_networks():
    """Unload every network that is not in use."""
    with _cache_lock:
        _cache.clear()


def get_upscaler(model_id: str, *, scale: int, denoise: float, bits: int, device: str, tile: int, progress=None):
    model = models.find(model_id)
    denoise = round(denoise * 20) / 20 if model.weak_denoise else 1.0

    def build():
        if model.temporal:
            from .video_model import VideoUpscaler

            return VideoUpscaler(model, scale=scale, bits=bits, device=device, tile=tile, progress=progress)
        return Upscaler(model, scale=scale, denoise=denoise, bits=bits, device=device, tile=tile, progress=progress)

    network = reuse(("upscaler", model_id, scale, denoise, bits, device, tile), build, keep=1)
    network._progress = progress
    return network
