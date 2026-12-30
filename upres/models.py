"""Model catalogue, weight download, and PyTorch-checkpoint -> ONNX conversion.

The published weights are PyTorch ``.pth`` files. Rather than make everyone install
several gigabytes of PyTorch just to read them, this module parses the checkpoint
directly and writes out the equivalent ONNX graph, which ONNX Runtime can execute on
NVIDIA, AMD, Intel and Apple GPUs or on the CPU.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import pickle
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .components import data_dir

_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download/"


@dataclass(frozen=True)
class Weights:
    path: str           # relative to the Real-ESRGAN releases, or a full address
    sha256: str
    megabytes: int = 0

    @property
    def url(self) -> str:
        return self.path if "://" in self.path else _RELEASES + self.path

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    summary: str
    scale: int
    weights: Weights
    megabytes: int
    heavy: bool = False
    # Second checkpoint trained without denoising. Blending the two sets of weights
    # gives a continuous denoise control.
    weak_denoise: Weights | None = None
    temporal: bool = False   # looks at neighbouring frames
    own: bool = False        # added by the user, see own_models


MODELS: dict[str, Model] = {
    m.id: m
    for m in (
        Model(
            "general",
            "General",
            "Fast all-rounder for camera footage, with adjustable noise removal.",
            4,
            Weights("v0.2.5.0/realesr-general-x4v3.pth",
                    "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
            5,
            weak_denoise=Weights("v0.2.5.0/realesr-general-wdn-x4v3.pth",
                                 "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca"),
        ),
        Model(
            "detail",
            "Detail 4x",
            "Large network. Rebuilds the most texture from small or damaged sources.",
            4,
            Weights("v0.1.0/RealESRGAN_x4plus.pth",
                    "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
            64,
            heavy=True,
        ),
        Model(
            "detail2x",
            "Detail 2x",
            "Large network tuned for 2x. A good fit for 1080p to 4K.",
            2,
            Weights("v0.2.1/RealESRGAN_x2plus.pth",
                    "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"),
            64,
            heavy=True,
        ),
        Model(
            "video",
            "Video",
            "Combines detail from neighbouring frames. Usually the steadiest for real footage.",
            4,
            # The variant trained without a discriminator. The other one is sharper, but
            # speckles smooth surfaces and shimmers more than the single-frame models.
            Weights("https://download.openmmlab.com/mmediting/restorers/real_basicvsr/"
                    "realbasicvsr_wogan_c64b20_2x30x8_lr1e-4_300k_reds_20211027-0e2ff207.pth",
                    "0e2ff2070a160bf19b26c194f82a0ee2ca8c6c4395a2bf927c768de048f156c1"),
            51,
            heavy=True,
            temporal=True,
        ),
        Model(
            "animation",
            "Animation",
            "Fast, and trained for steady line art in cartoons and anime.",
            4,
            Weights("v0.2.5.0/realesr-animevideov3.pth",
                    "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"),
            3,
        ),
        Model(
            "animation-detail",
            "Animation detail",
            "Slower and crisper line art. Best on clean, high-quality drawings.",
            4,
            Weights("v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                    "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"),
            17,
            heavy=True,
        ),
    )
}

# Networks that do one job each, whatever the upscaling model is.
INTERPOLATION = Weights("https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.pkl",
                        "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f", 25)
LINES = Weights("https://raw.githubusercontent.com/sekrit-twc/znedi3/696db243f1f85dd860972736fce31d02ba03a486/nnedi3_weights.bin",
                "27f382430435bb7613deb1c52f3c79c300c9869812cfe29079432a9c82251d42", 14)
FACES = Weights("https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth",
                "07404d446d62ca3d5ed38b1de09a947a1e77d46dbccec961a74d713a8f24ace0", 291)
FACE_FINDER = Weights("https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/"
                      "3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx/yunet_n_640_640.onnx",
                      "25a606a145a5b6d7271ae138fbd00eba91dad8b83222ae3f2c7ecd0f4a7b0e31", 1)



def available() -> dict[str, Model]:
    """The models above and those that the user added."""
    from . import own_models

    return {**MODELS, **own_models.everything()}


def find(id_: str) -> Model:
    model = MODELS.get(id_) or available().get(id_)
    if not model:
        raise ValueError(f"The model {id_.partition(':')[2] or id_} is no longer there. Choose another, or add it again.")
    return model


# --- Storage -----------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def downloaded(*files: Weights) -> bool:
    return all((data_dir() / "weights" / w.filename).exists() for w in files)


def weights_ready(model: Model) -> bool:
    if model.own:
        return True
    return downloaded(model.weights, *([model.weak_denoise] if model.weak_denoise else []))


def fetch(weights: Weights, progress: Callable[[str], None] | None = None) -> Path:
    """Return a local copy of the weights, downloading and verifying them if needed."""
    folder = data_dir() / "weights"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / weights.filename
    if target.exists():
        return target
    partial = target.with_name(target.name + ".part")
    try:
        request = urllib.request.Request(weights.url, headers={"User-Agent": "upres"})
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(1 << 18):
                out.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(f"Downloading model, {done * 100 // total}%")
    except OSError as e:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the AI model ({e}). Check your internet connection, or download "
            f"{weights.url} yourself and put it in {folder}."
        ) from e
    if _sha256(partial) != weights.sha256:
        partial.unlink()
        raise RuntimeError(f"The downloaded model {weights.filename} is corrupt. Please try again.")
    os.replace(partial, target)
    return target


# --- Reading .pth checkpoints --------------------------------------------------

_STORAGE_TYPES = {"FloatStorage": "<f4", "HalfStorage": "<f2", "DoubleStorage": "<f8", "BFloat16Storage": "bf16",
                  "LongStorage": "<i8", "IntStorage": "<i4", "ShortStorage": "<i2", "CharStorage": "i1", "ByteStorage": "u1",
                  "BoolStorage": "?"}


def _numbers(raw: bytes, kind: str) -> np.ndarray:
    if kind == "bf16":   # the upper half of a 32-bit number
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, kind)


class _Tensor:
    """A tensor whose values may only be read after the pickle that describes it."""

    def __init__(self, storage: dict, offset, size, stride, *_unused):
        self.storage, self.offset, self.size, self.stride = storage, offset, size, stride

    def array(self) -> np.ndarray:
        data = self.storage["data"]
        # Sizes come from the file, so make sure that they stay within it.
        whole = [self.offset, *self.size, *self.stride]
        if len(self.size) != len(self.stride) or not all(type(n) is int and n >= 0 for n in whole) \
                or np.prod([float(n) for n in self.size]) > len(data) \
                or all(self.size) and self.offset + sum((n - 1) * s for n, s in zip(self.size, self.stride)) >= len(data):
            raise pickle.UnpicklingError("Checkpoint describes more than it contains")
        view = np.lib.stride_tricks.as_strided(data[self.offset:], self.size,
                                               [s * data.itemsize for s in self.stride])
        return np.array(view, dtype=np.float32)


class _Ignored:
    """Stands in for anything else in a checkpoint, such as training settings. It never does anything."""

    def __new__(cls, *_a, **_k):
        return super().__new__(cls)

    def __init__(self, *_a, **_k):
        pass

    def __setstate__(self, _state):
        pass

    def __setitem__(self, _key, _value):
        pass

    def append(self, _item):
        pass

    extend = add = append


class _CheckpointUnpickler(pickle.Unpickler):
    """Unpickler that can only build tensors and dicts, so a hostile file cannot run code."""

    def __init__(self, file):
        super().__init__(file)
        self.storages: dict[str, dict] = {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) in (("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor")):     # the second one in very old files
            return _Tensor
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return lambda data, *_: data
        if module == "torch" and name in _STORAGE_TYPES:
            return _STORAGE_TYPES[name]
        return _Ignored

    def persistent_load(self, pid):
        _kind, dtype, key, *_ = pid
        if not isinstance(dtype, str):
            raise pickle.UnpicklingError("Checkpoint contains an unknown kind of number")
        return self.storages.setdefault(key, {"dtype": dtype})


_LARGEST = 2 << 30   # bytes of weights


def read_checkpoint(path: Path) -> dict[str, np.ndarray]:
    """The weights in a ``.pth`` file, in either of the two formats PyTorch has used."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > _LARGEST:
                raise ValueError("Checkpoint is too large")
            index = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
            with archive.open(index) as f:
                reader = _CheckpointUnpickler(f)
                data = reader.load()
            for key, storage in reader.storages.items():
                raw = archive.read(f"{index.rsplit('/', 1)[0]}/data/{key}")
                storage["data"] = _numbers(raw, storage["dtype"])
    else:
        with open(path, "rb") as f:
            for _ in range(3):  # magic number, protocol version, system information
                _CheckpointUnpickler(f).load()
            reader = _CheckpointUnpickler(f)
            data = reader.load()
            for key in _CheckpointUnpickler(f).load():
                count, dtype = int.from_bytes(f.read(8), "little"), reader.storages[key]["dtype"]
                reader.storages[key]["data"] = _numbers(f.read(count * (2 if dtype == "bf16" else np.dtype(dtype).itemsize)), dtype)
    for key in ("params_ema", "params-ema", "params", "state_dict", "model_state_dict", "g_ema", "generator", "model", "weights"):
        if isinstance(data, dict) and isinstance(data.get(key), dict):
            data = data[key]
            break
    if not isinstance(data, dict):
        raise pickle.UnpicklingError("Checkpoint contains no weights")
    return {str(k): v.array() for k, v in data.items() if isinstance(v, _Tensor)}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    kinds = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "bf16", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1", "U8": "u1", "BOOL": "?"}
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    out = {}
    for name, about in header.items():
        if name != "__metadata__":
            a, b = about["data_offsets"]
            if not 0 <= a <= b <= len(raw) - start:
                raise ValueError("File describes more than it contains")
            out[name] = _numbers(raw[start + a:start + b], kinds[about["dtype"]]).reshape(about["shape"]).astype(np.float32)
    return out


def blend_checkpoints(a: dict, b: dict, weight_a: float) -> dict[str, np.ndarray]:
    return {k: a[k] * weight_a + b[k] * (1.0 - weight_a) for k in a}


# --- Building ONNX graphs ------------------------------------------------------

def as_bytes(frame: np.ndarray) -> np.ndarray:
    """A frame as networks take it. 16-bit colors become pairs of bytes, because TensorRT refuses 16-bit integers."""
    return frame if frame.dtype == np.uint8 else frame.astype("<u2", copy=False).view(np.uint8)


def from_bytes(frame: np.ndarray) -> np.ndarray:
    """The reverse of ``as_bytes``, for what networks return."""
    return frame if frame.shape[-1] == 3 else frame.view("<u2")


class _Graph:
    """Small helper for emitting an ONNX graph layer by layer."""

    def __init__(self, half: bool):
        self.nodes, self.initializers = [], []
        self.float = np.float16 if half else np.float32
        self._count = 0

    def constant(self, value: np.ndarray) -> str:
        from onnx import numpy_helper

        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(self, kind: str, *inputs: str, **attributes) -> str:
        from onnx import helper

        self._count += 1
        out = f"t{self._count}"
        self.nodes.append(helper.make_node(kind, list(inputs), [out], **attributes))
        return out

    def conv(self, x: str, state: dict, key: str, stride: int = 1, pads: list[int] | None = None) -> str:
        weight, bias = state[f"{key}.weight"], state[f"{key}.bias"]
        return self.op("Conv", x, self.constant(weight.astype(self.float)),
                       self.constant(bias.astype(self.float)), kernel_shape=list(weight.shape[2:]),
                       strides=[stride] * 2, pads=pads or [weight.shape[-1] // 2] * 4)

    def scalar(self, value: float, dtype=None) -> str:
        return self.constant(np.array(value, dtype=dtype or self.float))

    def frame(self, name: str, bits: int) -> str:
        """The colors of an ``as_bytes`` input in 32-bit precision, still ``[1, H, W, 3]``."""
        from onnx import TensorProto

        x = self.op("Cast", name, to=TensorProto.FLOAT)
        if bits == 8:
            return x
        low, high = (self.op("Gather", x, self.constant(np.array(which, np.int64)), axis=3) for which in ([0, 2, 4], [1, 3, 5]))
        return self.op("Add", low, self.op("Mul", high, self.scalar(256.0, np.float32)))

    def to_frame(self, x: str, name: str, bits: int):
        """The reverse of ``frame``, for whole numbers."""
        from onnx import TensorProto, helper

        if bits == 16:
            high = self.op("Floor", self.op("Mul", x, self.scalar(1 / 256, np.float32)))
            low = self.op("Sub", x, self.op("Mul", high, self.scalar(256.0, np.float32)))
            order = self.constant(np.array([0, 3, 1, 4, 2, 5], np.int64))
            x = self.op("Gather", self.op("Concat", low, high, axis=3), order, axis=3)
        self.nodes.append(helper.make_node("Cast", [x], [name], to=TensorProto.UINT8))

    def nearest(self, x: str, scale: int) -> str:
        scales = self.constant(np.array([1, 1, scale, scale], dtype=np.float32))
        return self.op("Resize", x, "", scales, mode="nearest", nearest_mode="floor",
                       coordinate_transformation_mode="asymmetric")


def _compact(g: _Graph, state: dict, x: str) -> tuple[str, int]:
    """SRVGGNetCompact: a plain conv/PReLU stack with one pixel-shuffle at the end."""
    last = max(int(k.split(".")[1]) for k in state)
    channels = state[f"body.{last}.weight"].shape[0]
    scale = round((channels / 3) ** 0.5)
    y = x
    for i in range(last + 1):
        if state[f"body.{i}.weight"].ndim == 1:
            slope = state[f"body.{i}.weight"].reshape(-1, 1, 1).astype(g.float)
            y = g.op("PRelu", y, g.constant(slope))
        else:
            y = g.conv(y, state, f"body.{i}")
    if scale == 1:
        return g.op("Add", y, x), scale
    y = g.op("DepthToSpace", y, blocksize=scale, mode="CRD")
    return g.op("Add", y, g.nearest(x, scale)), scale


def _span(g: _Graph, state: dict, x: str) -> tuple[str, int]:
    """SPAN: convolutions that weigh their own output, with its training layers already merged."""
    if state["normalize"]:
        mean = g.constant(np.array([0.4488, 0.4371, 0.4040], g.float).reshape(1, 3, 1, 1))
        x = g.op("Mul", g.op("Sub", x, mean), g.scalar(255.0))

    def silu(v):
        return g.op("Mul", v, g.op("Sigmoid", v))

    first = y = g.conv(x, state, "conv_1")
    outputs, inside = [], None
    for b in range(1, 7):
        inside = silu(g.conv(y, state, f"block_{b}.c1_r"))   # passed on after the activation, as the original does it in place
        out = g.conv(silu(g.conv(inside, state, f"block_{b}.c2_r")), state, f"block_{b}.c3_r")
        y = g.op("Mul", g.op("Add", out, y), g.op("Sub", g.op("Sigmoid", out), g.scalar(0.5)))
        outputs.append(y)
    y = g.op("Concat", first, g.conv(y, state, "conv_2"), outputs[0], inside, axis=1)
    y = g.conv(g.conv(y, state, "conv_cat"), state, "upsampler.0")
    scale = round((state["upsampler.0.weight"].shape[0] / 3) ** 0.5)
    return (g.op("DepthToSpace", y, blocksize=scale, mode="CRD") if scale > 1 else y), scale


def enlargements(state: dict) -> int:
    """How many times an ESRGAN network doubles the size."""
    return sum(bool(re.fullmatch(r"conv_up\d\.weight", k)) for k in state)


def _rrdb(g: _Graph, state: dict, x: str) -> tuple[str, int]:
    """RRDBNet: the residual-in-residual dense network from ESRGAN."""
    fifth = g.scalar(0.2)

    def act(v):
        return g.op("LeakyRelu", v, alpha=0.2)

    ups = enlargements(state)
    shrink = {3: 1, 12: 2, 48: 4}[state["conv_first.weight"].shape[1]]
    if shrink > 1:
        # Same channel order as torch's pixel_unshuffle.
        x = g.op("SpaceToDepth", x, blocksize=shrink)
        block = shrink ** 2
        order = [b * 3 + c for c in range(3) for b in range(block)]
        x = g.op("Gather", x, g.constant(np.array(order, dtype=np.int64)), axis=1)
    first = g.conv(x, state, "conv_first")
    y = first
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("body."))
    for b in range(blocks):
        block_in = y
        for r in (1, 2, 3):
            features = [y]
            for c in (1, 2, 3, 4):
                joined = features[0] if c == 1 else g.op("Concat", *features, axis=1)
                features.append(act(g.conv(joined, state, f"body.{b}.rdb{r}.conv{c}")))
            out = g.conv(g.op("Concat", *features, axis=1), state, f"body.{b}.rdb{r}.conv5")
            y = g.op("Add", g.op("Mul", out, fifth), y)
        y = g.op("Add", g.op("Mul", y, fifth), block_in)
    y = g.op("Add", first, g.conv(y, state, "conv_body"))
    for i in range(ups):
        y = act(g.conv(g.nearest(y, 2), state, f"conv_up{i + 1}"))
    return g.conv(act(g.conv(y, state, "conv_hr")), state, "conv_last"), 2 ** ups // shrink


def build_onnx(state: dict[str, np.ndarray], *, half: bool, bits: int, shrink: int = 1) -> bytes:
    """Build a model taking and returning integer RGB frames, ``[1, H, W, 3]`` or with 16 bits ``[1, H, W, 6]``.

    Conversion to and from floating point lives inside the graph so it runs on the GPU,
    and only compact integer images cross the PCIe bus. ``shrink`` averages the result
    down by that factor for the same reason: a 4x network used for 2x output never has
    to send the full 4x image back.
    """
    import onnx
    from onnx import TensorProto, helper

    g = _Graph(half)
    depth = 3 * bits // 8
    peak = float((1 << bits) - 1)

    x = g.frame("frame", bits)
    x = g.op("Mul", x, g.scalar(1.0 / peak, np.float32))
    if half:
        x = g.op("Cast", x, to=TensorProto.FLOAT16)
    x = g.op("Transpose", x, perm=[0, 3, 1, 2])
    y, _scale = (_rrdb if "conv_first.weight" in state else _span if "conv_cat.weight" in state else _compact)(g, state, x)
    if shrink > 1:
        y = g.op("AveragePool", y, kernel_shape=[shrink, shrink], strides=[shrink, shrink])
    y = g.op("Transpose", y, perm=[0, 2, 3, 1])
    if half:
        y = g.op("Cast", y, to=TensorProto.FLOAT)
    # Scale only after returning to float32: 65535 does not fit in half precision.
    y = g.op("Mul", y, g.scalar(peak, np.float32))
    y = g.op("Clip", y, g.scalar(0.0, np.float32), g.scalar(peak, np.float32))
    y = g.op("Round", y)
    g.to_frame(y, "upscaled", bits)

    graph = helper.make_graph(
        g.nodes, "upres",
        [helper.make_tensor_value_info("frame", TensorProto.UINT8, [1, "height", "width", depth])],
        [helper.make_tensor_value_info("upscaled", TensorProto.UINT8, [1, "out_height", "out_width", depth])],
        g.initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="upres")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString()


_build_lock = threading.Lock()


def load_model(model: Model, *, denoise: float, half: bool, bits: int, shrink: int,
               progress: Callable[[str], None] | None = None) -> bytes:
    """Fetch weights if necessary and return a ready-to-run ONNX model."""
    with _build_lock:
        if model.own:
            from . import own_models
            state = own_models.load(model)
        else:
            state = read_checkpoint(fetch(model.weights, progress))
        if model.weak_denoise and denoise < 1.0:
            weak = read_checkpoint(fetch(model.weak_denoise, progress))
            state = blend_checkpoints(state, weak, denoise)
        if progress:
            progress("Preparing model")
        return build_onnx(state, half=half, bits=bits, shrink=shrink)
