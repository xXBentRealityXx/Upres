"""Uses NVIDIA TensorRT for the networks that it speeds up on this particular graphics card.

Whether TensorRT helps depends on the network, the card and the driver. So the first time each
network runs at a real picture size, the same sample goes through CUDA and through TensorRT.
TensorRT is kept only if its result matches and it is clearly faster. The outcome is remembered.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import components, models

PLUGIN = "onnxruntime_ep_nv_tensorrt_rtx"   # NVIDIA's package for RTX 30-series cards and newer
SMALLEST = 150_000    # pixels; smaller samples say little about real frames
WORTH = 0.95          # keep TensorRT when it needs less than this part of the time CUDA needs
ATTEMPTS = 3          # tests without a result, because the program was closed or memory was full
PATIENCE = 300        # seconds for one test
GRAPHS = 2            # raise when networks change enough for old results to be wrong

used: dict[str, str] = {}   # network name to "tensorrt" or "cuda", for this run of the program
_lock = threading.RLock()


def _file():
    return components.data_dir() / "tensorrt.json"


def _records() -> dict:
    try:
        found = json.loads(_file().read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def _record(key: str, **values) -> None:
    records = _records()
    records[key] = values
    unfinished = _file().with_suffix(".part")
    try:
        unfinished.write_text(json.dumps(records, indent=1), encoding="utf-8")
        os.replace(unfinished, _file())
    except OSError:
        pass   # only means that it is tested again next time


def forget() -> None:
    """Test every network again."""
    _file().unlink(missing_ok=True)


@functools.lru_cache
def provider() -> tuple[str, str] | None:
    """The name and version of the TensorRT provider if it runs on this computer."""
    if os.environ.get("UPRES_TENSORRT") == "0":
        return None
    try:
        import onnxruntime as ort
        import onnxruntime_ep_nv_tensorrt_rtx as plugin

        name = plugin.get_ep_name()
        ort.register_execution_provider_library(name, plugin.get_library_path())
        if any(device.ep_name == name for device in ort.get_ep_devices()):
            return name, plugin.__version__
        print("TensorRT does not support this graphics card", file=sys.stderr)
    except ImportError:
        pass
    except Exception as e:  # ONNX Runtime raises many unrelated exception types
        print(f"TensorRT is not available: {e}", file=sys.stderr)
    return None


def _key(name: str) -> str:
    return f"{name} {provider()[1]} {components.nvidia_driver()} {GRAPHS}"


def providers() -> list:
    """TensorRT, with CUDA for the few steps it does not support."""
    name, version = provider()
    cache = components.data_dir() / "tensorrt" / version
    cache.mkdir(parents=True, exist_ok=True)
    return [(name, {"nv_runtime_cache_path": str(cache)})]


def sample(inputs: list) -> dict[str, np.ndarray]:
    """Plausible data for a network: smooth pictures, faint features and slight motion."""
    out, rng = {}, np.random.default_rng(0)
    for number, item in enumerate(inputs):
        shape, kind = [int(v) for v in item.shape], item.type
        if kind == "tensor(int64)":
            out[item.name] = np.zeros(shape, np.int64)
            continue
        dtype = {"tensor(uint8)": np.uint8, "tensor(float16)": np.float16}.get(kind, np.float32)
        if len(shape) < 4:
            out[item.name] = np.full(shape, 0.5, dtype)
            continue
        pairs = dtype == np.uint8 and shape[3] == 6    # 16-bit colors, see models.as_bytes
        if pairs:
            dtype, shape = np.uint16, [*shape[:3], 3]
        last = dtype in (np.uint8, np.uint16) or shape[3] == 3   # colors come last
        height, width, depth = (shape[1:4] if last else (shape[2], shape[3], shape[1]))
        y, x = np.mgrid[:height, :width].astype(np.float32)
        phase = rng.uniform(0, 6, depth)
        x += 2 * number     # inputs that show the same scene are a little apart
        waves = np.stack([np.sin(x / (9 + c % 5) + p) * np.cos(y / (7 + c % 7) - p) for c, p in enumerate(phase)], -1 if last else 0)
        if dtype in (np.uint8, np.uint16):
            values = (0.5 + 0.4 * waves) * np.iinfo(dtype).max
        elif depth == 3:
            values = 0.5 + 0.4 * waves
        else:
            values = waves * (2 if depth == 2 else 0.1)
        values = values.astype(dtype)[None]
        out[item.name] = models.as_bytes(values) if pairs else values
    return out


def matches(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == np.uint8:
        a, b = models.from_bytes(a), models.from_bytes(b)
    peak = np.iinfo(a.dtype).max if a.dtype.kind == "u" else max(float(np.abs(a.astype(np.float32)).max()), 1e-3)
    gap = np.abs(a.astype(np.float32) - b.astype(np.float32)) / peak
    return bool(np.isfinite(gap).all() and gap.mean() < 0.004 and (gap > 0.06).mean() < 0.002)


def _measure(session, runs: int = 3) -> tuple[np.ndarray, float]:
    """The result and the seconds it takes. Features stay on the card, as they do in real use."""
    import onnxruntime as ort

    output, binding = session.get_outputs()[0], session.io_binding()
    held = []   # the binding does not keep its inputs alive
    for name, value in sample(session.get_inputs()).items():
        if value.dtype.kind == "f" and value.ndim == 4:
            value = ort.OrtValue.ortvalue_from_numpy(value, PLACE, 0)
            binding.bind_ortvalue_input(name, value)
        else:
            binding.bind_cpu_input(name, value)
        held.append(value)
    place = "cpu" if output.type.startswith("tensor(uint") else PLACE
    times = []
    for _ in range(runs + 1):   # the first run includes one-time setup
        binding.clear_binding_outputs()
        binding.bind_output(output.name, place)
        began = time.perf_counter()
        session.run_with_iobinding(binding)
        times.append(time.perf_counter() - began)
        if len(times) > 1 and sum(times) > 8:
            break
    return np.array(binding.get_outputs()[0].numpy()), min(times[1:])


PLACE = "cuda"


@dataclasses.dataclass
class Graph:
    onnx: bytes
    save_memory: bool = False
    sizes: dict[str, int] = dataclasses.field(default_factory=dict)


def open_best(name: str, pixels: int, graph: Graph, start: Callable, progress: Callable[[str], None] | None = None):
    """A session for the network, on TensorRT if that is better. ``start`` is ``engine._open_session``."""
    def open_with(first: list):
        return start(graph.onnx, "cuda", graph.save_memory, first, graph.sizes)

    if not name or pixels < SMALLEST or provider() is None:
        return open_with([])
    with _lock:
        key = _key(name)
        found = _records().get(key, {})
        if "best" not in found and found.get("tries", 0) >= ATTEMPTS:
            found = {"best": "cuda", "why": "the test did not finish"}
            _record(key, **found)
        if "best" not in found:
            if progress:
                progress("Finding the fastest way to run this model, first time only")
            _record(key, tries=found.get("tries", 0) + 1)
            found = _trial(graph)
            print(f"{name}: {found}", file=sys.stderr)
            if "best" in found:
                _record(key, **found)
        if found.get("best") == "tensorrt" and not found.get("proven"):
            # It worked in a process of its own. Should it take this one down, the next start uses CUDA.
            _record(key, best="cuda", why="it stopped the program")
        if found.get("best") == "tensorrt":
            try:
                session = open_with(providers())
                if not found.get("proven"):
                    _measure(session, 1)
                    _record(key, **found, proven=True)
                used[name] = "tensorrt"
                return session
            except Exception as e:  # ONNX Runtime raises many unrelated exception types
                _record(key, best="cuda", why=str(e)[:300])
        used[name] = "cuda"
        return open_with([])


def _trial(graph: Graph) -> dict:
    """Compare both ways in a process of its own, because trouble in a graphics driver can end a program."""
    with tempfile.TemporaryDirectory(prefix="upres-trial-") as folder:
        task = Path(folder, "task")
        task.write_bytes(pickle.dumps(graph))
        code = "import json, sys; sys.path[:] = json.loads(sys.argv[1]); from upres import faster; faster._try_out(sys.argv[2])"
        try:
            ended = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", code, json.dumps(sys.path), str(task)],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=PATIENCE, **components.NO_WINDOW)
        except subprocess.TimeoutExpired:
            return {"best": "cuda", "why": "it took too long to start"}
        except OSError as e:
            return {"why": str(e)}
        try:
            return json.loads(task.with_name("result").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"best": "cuda", "why": f"it crashed with code {ended.returncode & 0xFFFFFFFF:#x}"}


def _try_out(task: str) -> None:
    """The work of that process. Nothing in ``result`` means that it was brought down."""
    from . import engine

    graph = pickle.loads(Path(task).read_bytes())
    if provider() is None:
        found = {"why": "TensorRT did not start"}
    else:
        found = _compare(lambda first: engine._open_session(graph.onnx, "cuda", graph.save_memory, first, graph.sizes))
    Path(task).with_name("result").write_text(json.dumps(found), encoding="utf-8")


def _compare(start: Callable[[list], object]) -> dict:
    """What is best, or only why that could not be found out."""
    try:
        expected, plain = _measure(start([]))
    except Exception as e:  # ONNX Runtime raises many unrelated exception types
        return {"why": f"CUDA failed: {e}"[:300]}
    try:
        session = start(providers())
        if not any(part.ep_name == provider()[0] for part in session.get_provider_graph_assignment_info()):
            return {"best": "cuda", "why": "it does not support this model"}
        result, quick = _measure(session)
    except Exception as e:  # ONNX Runtime raises many unrelated exception types
        full = any(s in str(e).lower() for s in ("out of memory", "failed to allocate", "alloc_failed"))
        return ({} if full else {"best": "cuda"}) | {"why": str(e)[:300]}
    if not matches(expected, result):
        return {"best": "cuda", "why": "the picture was different"}
    return {"best": "tensorrt" if quick < WORTH * plain else "cuda", "cuda": round(plain, 4), "tensorrt": round(quick, 4)}


def distrust(error: Exception) -> bool:
    """After an unexpected failure: stop using TensorRT for what it runs now. False if it runs nothing."""
    with _lock:
        names = [name for name, kind in used.items() if kind == "tensorrt"]
        for name in names:
            used[name] = "cuda"
            _record(_key(name), best="cuda", why=f"failed later: {error}"[:300])
        return bool(names)


def describe(name: str) -> str:
    """What was found out about a network, for the speed test."""
    if provider() is None:
        return ""
    found = _records().get(_key(name), {})
    if found.get("best") == "tensorrt":
        return f"TensorRT, {found['cuda'] / found['tensorrt']:.1f}x as fast as CUDA"
    if "tensorrt" in found:
        return "CUDA, TensorRT was not faster"
    return f"CUDA, TensorRT did not work: {found['why']}" if "why" in found else ""
