"""Rebuilds the missing lines of interlaced video with networks.

Each field has every second line of a moment in time. A small network (NNEDI3) draws the lines
in between from that field alone, which gives a complete but slightly unsteady picture. The
fields just before and after often hold what is really there, either in the same place or moved.
A second network, trained for Upres, decides for every pixel how far to trust each of them. It
only ever mixes these pictures, so it cannot invent anything, and the lines that were recorded
stay exactly as they are.
"""

from __future__ import annotations

import collections
import functools
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from onnx import TensorProto

from . import color, ffmpeg, models, networks
from .engine import first_working, open_session, reuse

_NEURONS, _TALL, _WIDE = 64, 6, 32
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _drawing_weights(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two networks with 64 neurons that look at 32 by 6 pixels, from the file of all sizes."""
    raw = np.fromfile(path, "<f4")
    area, count = _WIDE * _TALL, _NEURONS
    at = 252 + 840      # after those that only choose where to look closer
    for neurons in (16, 32, 64):
        for wide, tall in ((8, 6), (16, 6), (32, 6), (48, 6), (8, 4), (16, 4), (32, 4)):
            if (neurons, wide, tall) == (_NEURONS, _WIDE, _TALL):
                break
            at += 4 * neurons * (wide * tall + 1)
        else:
            continue
        break
    kernels = raw[at:at + 2 * count * area].reshape(2 * count, area).copy()
    offsets = raw[at + 2 * count * area:at + 2 * count * (area + 1)].copy()
    kernels -= kernels.mean(1, keepdims=True)
    kernels[:count] -= kernels[:count].mean(0, keepdims=True)
    offsets[:count] -= offsets[:count].mean()
    return kernels, offsets


def _drawing_graph(kernels: np.ndarray, offsets: np.ndarray) -> bytes:
    """Recorded lines ``[1, 1, h + 5, w + 31]`` to missing lines ``[1, 1, h, w]``."""
    g = networks._MotionGraph(False)
    box = g.f32(np.full((1, 1, _TALL, _WIDE), 1 / (_TALL * _WIDE)))
    mean = g.op("Conv", "lines", box)
    square = g.op("Conv", g.op("Mul", "lines", "lines"), box)
    spread = g.op("Sqrt", g.op("Max", g.op("Sub", square, g.op("Mul", mean, mean)), g.f32(1e-7)))
    y = g.op("Conv", "lines", g.f32(kernels.reshape(-1, 1, _TALL, _WIDE)))
    y = g.op("Add", g.op("Div", y, spread), g.f32(offsets.reshape(1, -1, 1, 1)))
    choice, value = (g.op("Gather", y, g.ints(*r), axis=1) for r in (range(_NEURONS), range(_NEURONS, 2 * _NEURONS)))
    y = g.op("Mul", g.op("Softmax", choice, axis=1), g.op("Softsign", value))
    y = g.op("Mul", g.op("ReduceSum", y, g.ints(1), keepdims=1), g.f32(5))
    g.op_named("Add", "missing", g.op("Mul", y, spread), mean)
    return networks._finish(g, [("lines", TensorProto.FLOAT, [1, 1, "high", "wide"])], [("missing", TensorProto.FLOAT, [1, 1, "h", "w"])])


def _trust_graph(state: dict[str, np.ndarray]) -> bytes:
    """Seven pictures folded to ``[1, 14, h, w]`` to how much of the first five goes into each missing pixel."""
    g = networks._MotionGraph(False)
    act = lambda x: g.op("LeakyRelu", x, alpha=0.1)  # noqa: E731
    conv = lambda x, key, pad, step=1: g.op("Conv", x, g.f32(state[f"{key}.weight"]), g.f32(state[f"{key}.bias"]),  # noqa: E731
                                            pads=pad * 2, dilations=[step, step])
    x = act(conv("pictures", "a", [1, 2]))
    for key, step in (("b", 1), ("c", 2), ("d", 1)):
        x = g.op("Add", x, act(conv(x, key, [step, step], step)))
    g.op_named("Softmax", "trust", conv(x, "e", [1, 1]), axis=1)
    return networks._finish(g, [("pictures", TensorProto.FLOAT, [1, 14, "h", "w"])], [("trust", TensorProto.FLOAT, [1, 5, "h", "w"])])


class Network:
    def __init__(self, device: str = "auto", progress=None):
        self._drawing = _drawing_graph(*_drawing_weights(models.fetch(models.LINES, progress)))
        with np.load(Path(__file__).with_name("deinterlace.npz")) as found:
            self._trust = _trust_graph({k: found[k].astype(np.float32) for k in found.files})
        self.device = first_working(device, self._try)

    def _try(self, device: str) -> str:
        self._sessions = [open_session(graph, device) for graph in (self._drawing, self._trust)]
        self.missing_lines(np.zeros((16, 32), np.float32), True)
        self.trust(np.zeros((7, 32, 32), np.float32))
        return device

    def missing_lines(self, lines: np.ndarray, top: bool) -> np.ndarray:
        """Draw the lines between these. ``top`` says that the recorded ones come first."""
        above = _TALL // 2 - 1 if top else _TALL // 2
        padded = cv2.copyMakeBorder(lines, above, _TALL - 1 - above, _WIDE // 2 - 1, _WIDE // 2, cv2.BORDER_REFLECT_101)
        return self._sessions[0].run(None, {"lines": padded[None, None]})[0][0, 0]

    def trust(self, pictures: np.ndarray) -> np.ndarray:
        """For pictures whose even lines are the recorded ones."""
        first = pictures[:1]
        x = np.concatenate([first - 0.5, (pictures[1:] - first) * 4])
        return self._sessions[1].run(None, {"pictures": np.concatenate([x[:, 0::2], x[:, 1::2]])[None]})[0][0]


def get_network(device: str, progress=None) -> Network:
    return reuse(("deinterlacer", device), lambda: Network(device, progress), keep=1)


def draw(frame: np.ndarray, top: bool, network: Network) -> np.ndarray:
    """Complete one field of a frame. Colors from 0 to 1, with the brightness as a fourth channel."""
    peak = 255 if frame.dtype == np.uint8 else 65535
    field = frame[0 if top else 1::2].astype(np.float32) / peak
    light = field @ _LUMA
    drawn = np.clip(network.missing_lines(light, top), 0, 1)
    # Color is stored coarsely anyway, so it is taken from between the lines.
    other = np.concatenate([field[1:], field[-1:]]) if top else np.concatenate([field[:1], field[:-1]])
    between = (field + other) / 2
    out = np.empty((2 * len(field), field.shape[1], 4), np.float32)
    here, gap = (0, 1) if top else (1, 0)
    out[here::2, :, :3], out[here::2, :, 3] = field, light
    out[gap::2, :, :3], out[gap::2, :, 3] = between + (drawn - between @ _LUMA)[..., None], drawn
    return out


class _Tools(threading.local):
    """What a thread cannot share with others."""
    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


_tools = _Tools()


@functools.lru_cache(2)
def _grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))


def _moved(picture: np.ndarray, to: np.ndarray) -> np.ndarray:
    """``picture`` with everything moved to where it is in ``to``."""
    grey = [np.uint8(np.clip(p[..., 3] * 255 + 0.5, 0, 255)) for p in (to, picture)]
    flow = _tools.flow.calc(*grey, None)
    flow[np.abs(flow).max(2) < 0.1] = 0
    x, y = _grid(*to.shape[:2])
    return cv2.remap(picture, x + flow[..., 0], y + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def combine(fields: list[np.ndarray | None], top: bool, network: Network) -> np.ndarray:
    """Finish the middle one of five completed fields. ``top`` says that its top lines were recorded."""
    now = fields[2]
    before2, before, _, after, after2 = (now if f is None else f for f in fields)
    choices = [now, *(now if f is now else _moved(f, now) for f in (before, after)), before, after]
    order = slice(None) if top else slice(None, None, -1)
    trust = network.trust(np.stack([p[order, :, 3] for p in (*choices, before2, after2)]))[:, order]
    out, gap = now[..., :3].copy(), 1 if top else 0
    out[gap::2] = sum(weight[..., None] * picture[gap::2, :, :3] for weight, picture in zip(trust, choices))
    return out


class Decoder:
    """Like ``ffmpeg.Decoder``, for interlaced video whose missing lines are rebuilt here."""

    def __init__(self, info: ffmpeg.VideoInfo, cleanup: ffmpeg.Cleanup, network: Network, *, bits: int = 8, start: float = 0.0,
                 duration: float | None = None, first: int = 0):
        self.fps, self.shape, self.dtype = cleanup.fps(info.fps), (info.height, info.width, 3), np.dtype(np.uint8 if bits == 8 else "<u2")
        self._top_first, self._each, self._first = cleanup.top_first, 1 if cleanup.deinterlace == "double" else 2, first
        self._network, self._frame = network, info.frame
        if start > 0:      # which of the fields is the first one at or after the start
            field = max(0, math.ceil(start * float(info.fps) * 2 - 0.01))
            if self._each == 1 and field % 2:
                duration = None if duration is None else duration + 0.5 / float(info.fps)
                first, self._first, field = first + 1, first + 1, field - 1
                start = max(0.0, (field - 0.5) / 2 / float(info.fps))
        self._skipped = max(0, first * self._each // 2 - 3)   # some earlier frames help to finish the first one
        self._source = ffmpeg.Decoder(ffmpeg.plain(info), ffmpeg.Cleanup("fields", cleanup.top_first, cleanup.deblock), bits=bits,
                                      start=start, duration=duration, first=self._skipped)
        self._pool = ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 4) - 2)))

    def _fields(self):
        """Every field, completed, with a number that changes at cuts."""
        scene, before = 0, None
        for frame in self._source:
            now = color.layout(frame)
            scene += before is not None and color.is_cut(before, now)
            before = now
            for top in (self._top_first, not self._top_first):
                yield draw(frame, top, self._network), scene

    def _finish(self, near: list, number: int) -> np.ndarray:
        scene = near[2][1]
        picture = combine([f[0] if f and f[1] == scene else None for f in near], self._top_first == (number % 2 == 0), self._network)
        if self._frame:
            picture = self._frame.apply(picture)
        peak = 255 if self.dtype == np.uint8 else 65535
        return np.ascontiguousarray(np.clip(picture * peak + 0.5, 0, peak).astype(self.dtype))

    def __iter__(self):
        near, waiting = collections.deque([None] * 5, 5), collections.deque()
        number = 2 * self._skipped - 3       # of the field in the middle

        def step(field):
            nonlocal number
            near.append(field)
            number += 1
            if near[2] and number % self._each == 0 and number // self._each >= self._first:
                waiting.append(self._pool.submit(self._finish, list(near), number))

        for field in self._fields():
            step(field)
            while len(waiting) > self._pool._max_workers:
                yield waiting.popleft().result()
        step(None)
        step(None)
        while waiting:
            yield waiting.popleft().result()

    def close(self):
        self._source.close()
        self._pool.shutdown(wait=True, cancel_futures=True)


def decode(info: ffmpeg.VideoInfo, cleanup: ffmpeg.Cleanup, *, device: str = "auto", **window):
    """The right decoder for these repairs."""
    if cleanup.ai and ffmpeg.plain(info).height % 2 == 0:
        return Decoder(info, cleanup, get_network(device), **window)
    return ffmpeg.Decoder(info, cleanup, **window)
