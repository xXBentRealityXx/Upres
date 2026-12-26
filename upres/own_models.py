"""Upscaling models that the user adds: ``.pth`` and ``.safetensors`` files made by the community.

A file is read without running anything in it, recognised by the names and shapes of its weights,
tried on a small picture, and kept in one form. Three families cover most of what is shared:
ESRGAN (three ways of naming), Compact (also called SRVGGNet) and SPAN.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

from . import models
from .components import data_dir
from .models import Model, Weights

PREFIX = "own:"
EXTENSIONS = (".pth", ".pt", ".safetensors")
LARGEST = 1 << 30
FAMILIES = "Upres can use models of the types ESRGAN, Compact (SRVGGNet) and SPAN"


class ModelError(ValueError):
    pass


# --- Recognising ---------------------------------------------------------------------------

def _renamed(state: dict, pattern: str, new) -> dict:
    return {(new(m) if (m := re.fullmatch(pattern, key)) else key): value for key, value in state.items()}


def _esrgan(state: dict) -> tuple[dict, int] | None:
    """All ways of naming become the one of Real-ESRGAN, with ``conv_up1`` to ``conv_up3``."""
    if "model.0.weight" in state and any(k.startswith("model.1.sub.") for k in state):
        trunk = max(int(m[1]) for k in state if (m := re.match(r"model\.1\.sub\.(\d+)\.", k)))
        tail = sorted({int(m[1]) for k in state if (m := re.fullmatch(r"model\.(\d+)\.weight", k))} - {0})
        if len(tail) < 2:
            return None
        names = {0: "conv_first", tail[-2]: "conv_hr", tail[-1]: "conv_last"} | {n: f"conv_up{i}" for i, n in enumerate(tail[:-2], 1)}
        state = _renamed(state, r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0\.(\w+)", lambda m: f"body.{m[1]}.rdb{m[2]}.conv{m[3]}.{m[4]}")
        state = _renamed(state, rf"model\.1\.sub\.{trunk}\.(weight|bias)", lambda m: f"conv_body.{m[1]}")
        state = _renamed(state, r"model\.(\d+)\.(\w+)", lambda m: f"{names[int(m[1])]}.{m[2]}")
    elif "RRDB_trunk.0.RDB1.conv1.weight" in state:
        state = _renamed(state, r"RRDB_trunk\.(\d+)\.RDB(\d)\.(.+)", lambda m: f"body.{m[1]}.rdb{m[2]}.{m[3]}")
        state = _renamed(state, r"(trunk_conv|upconv|HRconv)(\d?)\.(\w+)",
                         lambda m: {"trunk_conv": "conv_body", "upconv": f"conv_up{m[2]}", "HRconv": "conv_hr"}[m[1]] + "." + m[3])
    if "conv_first.weight" not in state or "body.0.rdb1.conv1.weight" not in state:
        return None
    into, width = state["conv_first.weight"].shape[1], state["conv_first.weight"].shape[0]
    blocks = 1 + max(int(m[1]) for k in state if (m := re.match(r"body\.(\d+)\.", k)))
    ups, grow = models.enlargements(state), state["body.0.rdb1.conv1.weight"].shape[0]
    if into in (1, 4):
        raise ModelError("This model works on one color channel or on transparency, not on color pictures.")
    if into not in (3, 12, 48):
        return None
    wanted = {"conv_first": (width, into, 3, 3), "conv_body": (width, width, 3, 3), "conv_hr": (width, width, 3, 3), "conv_last": (3, width, 3, 3)}
    wanted |= {f"conv_up{i + 1}": (width, width, 3, 3) for i in range(ups)}
    wanted |= {f"body.{b}.rdb{r}.conv{c}": (grow if c < 5 else width, width + (c - 1) * grow, 3, 3)
               for b in range(blocks) for r in (1, 2, 3) for c in (1, 2, 3, 4, 5)}
    scale = 2 ** ups // {3: 1, 12: 2, 48: 4}[into]
    return (state, scale) if _fits(state, wanted) else None


def _compact(state: dict) -> tuple[dict, int] | None:
    if not all(re.fullmatch(r"body\.\d+\.(weight|bias)", k) for k in state) or "body.0.weight" not in state:
        return None
    last = max(int(k.split(".")[1]) for k in state)
    if state.get(f"body.{last}.weight", np.empty(0)).ndim != 4 or state["body.0.weight"].ndim != 4:
        return None
    width, out, into = state["body.0.weight"].shape[0], *state[f"body.{last}.weight"].shape[:1], state["body.0.weight"].shape[1]
    if into in (1, 4):
        raise ModelError("This model works on one color channel or on transparency, not on color pictures.")
    scale = round((out / 3) ** 0.5)
    if last % 2 or 3 * scale ** 2 != out or into != 3:
        return None
    wanted = {f"body.{i}": (width, into if i == 0 else width, 3, 3) for i in range(0, last, 2)} | {f"body.{last}": (out, width, 3, 3)}
    slopes = {f"body.{i}.weight": state.pop(f"body.{i}.weight", None) for i in range(1, last, 2)}
    if any(s is None or s.ndim != 1 or s.shape[0] not in (1, width) for s in slopes.values()) or not _fits(state, wanted):
        return None
    return {**state, **{k: np.broadcast_to(s, width) for k, s in slopes.items()}}, scale


def _span(state: dict) -> tuple[dict, int] | None:
    if "conv_cat.weight" not in state or not any(k.startswith("block_1.c1_r.") for k in state):
        return None
    plain = state.pop("no_norm", None) is None
    layers = ["conv_1", "conv_2", *(f"block_{b}.c{c}_r" for b in range(1, 7) for c in (1, 2, 3))]
    out = {"normalize": np.array(1.0 if plain else 0.0, np.float32)}
    for layer in layers:
        parts = {k: state.pop(k) for k in list(state) if k.startswith(layer + ".")}
        if layer + ".sk.weight" in parts:
            out[layer + ".weight"], out[layer + ".bias"] = _merged(parts, layer)
        elif layer + ".eval_conv.weight" in parts:
            out[layer + ".weight"], out[layer + ".bias"] = parts[layer + ".eval_conv.weight"], parts[layer + ".eval_conv.bias"]
        else:
            return None
    width, into = out["conv_1.weight"].shape[:2]
    final = state.get("upsampler.0.weight")
    if into != 3 or final is None or final.shape[0] % 3:
        return None
    scale = round((final.shape[0] / 3) ** 0.5)
    wanted = {"conv_1": (width, 3, 3, 3), "conv_cat": (width, 4 * width, 1, 1), "upsampler.0": (3 * scale ** 2, width, 3, 3)}
    wanted |= {layer: (width, width, 3, 3) for layer in layers[1:]}
    norm = out.pop("normalize")
    whole = {**out, **state}
    return ({**whole, "normalize": norm}, scale) if _fits(whole, wanted) else None


def _merged(parts: dict, layer: str) -> tuple[np.ndarray, np.ndarray]:
    """SPAN trains three layers and a shortcut that together equal one 3x3 layer."""
    w1, w2, w3 = (parts[f"{layer}.conv.{i}.weight"].astype(np.float64) for i in range(3))
    b1, b2, b3 = (parts[f"{layer}.conv.{i}.bias"].astype(np.float64) for i in range(3))
    weight = np.einsum("oj,jkyx,ki->oiyx", w3[:, :, 0, 0], w2, w1[:, :, 0, 0])
    weight[:, :, 1, 1] += parts[f"{layer}.sk.weight"][:, :, 0, 0]
    bias = w3[:, :, 0, 0] @ (w2.sum(axis=(2, 3)) @ b1 + b2) + b3 + parts[f"{layer}.sk.bias"]
    return weight.astype(np.float32), bias.astype(np.float32)


def _fits(state: dict, wanted: dict[str, tuple]) -> bool:
    """Whether there is exactly what the network needs. Anything more is a variation with other steps."""
    shapes = {f"{k}.weight": shape for k, shape in wanted.items()} | {f"{k}.bias": shape[:1] for k, shape in wanted.items()}
    return set(state) == set(shapes) and all(state[k].shape == shape for k, shape in shapes.items())


def recognise(state: dict[str, np.ndarray]) -> tuple[dict, str, int]:
    """The weights under the names that Upres uses, the family, and how much the model enlarges."""
    for prefix in ("module.", "generator.", "net_g."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k.removeprefix(prefix): v for k, v in state.items()}
    for family, look in (("ESRGAN", _esrgan), ("Compact", _compact), ("SPAN", _span)):
        try:
            found = look(dict(state))
        except (KeyError, IndexError):   # half of it is there
            continue
        if found:
            if not 1 <= found[1] <= 8 or found[1] == 0:
                break
            return found[0], family, found[1]
    raise ModelError(f"This type of model is not supported. {FAMILIES}.")


# --- Keeping -------------------------------------------------------------------------------

def _folder() -> Path:
    folder = data_dir() / "models"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _describe(path: Path) -> Model | None:
    try:
        with np.load(path) as data:
            about = json.loads(str(data["_about"]))
        does = f"Made for {about['scale']}x." if about["scale"] > 1 else "Cleans up without enlarging."
        return Model(PREFIX + path.stem, path.stem, f"Added by you ({about['family']}). {does}",
                     int(about["scale"]), Weights(str(path), about["sha256"]), max(1, round(path.stat().st_size / 1e6)),
                     heavy=bool(about["heavy"]), own=True)
    except (OSError, ValueError, KeyError):
        return None


def everything() -> dict[str, Model]:
    found = map(_describe, sorted(_folder().glob("*.npz"), key=lambda p: p.stem.lower()))
    return {m.id: m for m in found if m}


def load(model: Model) -> dict[str, np.ndarray]:
    with np.load(model.weights.path) as data:
        return {k: data[k] for k in data.files if k != "_about"}


def _try_out(state: dict, scale: int):
    """Enlarge a small picture on the processor, to catch damaged files and models for other things."""
    import onnxruntime as ort

    rng = np.random.default_rng(4)
    picture = cv2.GaussianBlur(cv2.resize(rng.integers(20, 235, (5, 5, 3), np.uint8), (64, 64), interpolation=cv2.INTER_CUBIC), (0, 0), 1)
    quiet = ort.SessionOptions()
    quiet.log_severity_level = 4
    graph = models.build_onnx(state, half=False, bits=8)
    out = ort.InferenceSession(graph, quiet, providers=["CPUExecutionProvider"]).run(None, {"frame": picture[None]})[0][0]
    if out.shape != (64 * scale, 64 * scale, 3):
        raise ModelError(f"This type of model is not supported. {FAMILIES}.")
    back = cv2.resize(out, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
    back, wanted = (p[8:-8, 8:-8].astype(float) - p[8:-8, 8:-8].mean() for p in (back, picture))
    if (back * wanted).sum() < 0.7 * np.linalg.norm(back) * np.linalg.norm(wanted) + 1e-6:
        raise ModelError("This model does not return the picture it was given, so it is not for enlarging or cleaning up.")


def add(path: Path, name: str = "") -> Model:
    """Read, check and keep a model. ``name`` is that of the original file."""
    name = name or path.name
    stem, extension = os.path.splitext(name)
    if extension.lower() not in EXTENSIONS:
        raise ModelError("Models are files ending in .pth, .pt or .safetensors")
    if path.stat().st_size > LARGEST:
        raise ModelError("This file is too large to be a model that Upres can use")
    try:
        state = models.read_safetensors(path) if extension.lower() == ".safetensors" else models.read_checkpoint(path)
    except Exception as e:   # damaged files fail in every way there is
        raise ModelError(f"This file could not be read as a model. {FAMILIES}.") from e
    state, family, scale = recognise(state)
    if not all(np.isfinite(v).all() for v in state.values()):
        raise ModelError("This model is damaged: some of its numbers are missing.")
    _try_out(state, scale)
    digest = hashlib.sha256(b"".join(k.encode() + v.tobytes() for k, v in sorted(state.items()))).hexdigest()
    clean = " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", stem).split())[:60].strip(" .") or "Model"
    if re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", clean):   # names that Windows keeps to itself
        clean += " model"
    before = everything()
    for model in before.values():
        if model.weights.sha256 == digest:
            return model
    taken = {m.name.lower() for m in [*before.values(), *models.MODELS.values()]}
    final = next(n for i in range(1, 1000) if (n := clean if i == 1 else f"{clean} ({i})").lower() not in taken)
    about = {"family": family, "scale": scale, "sha256": digest, "heavy": sum(v.size for v in state.values()) > 2_000_000}
    new = _folder() / f"{final}.part"
    with new.open("wb") as file:
        np.savez(file, _about=json.dumps(about), **state)
    os.replace(new, _folder() / f"{final}.npz")
    return everything()[PREFIX + final]


def remove(id_: str):
    model = everything().get(id_)
    if model:
        Path(model.weights.path).unlink(missing_ok=True)
