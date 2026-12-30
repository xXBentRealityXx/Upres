"""Steps between the networks that a graphics card can take over from the processor.

Each one does the same as the code in ``temporal`` or ``color``, as a graph that ONNX Runtime runs. Some
frames of every export go through both. The card keeps the work only if the pictures match and it does
not take longer, so trouble with a card or a driver costs a little time and nothing else.
"""

from __future__ import annotations

import collections
import os
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np

from . import engine, models, networks
from .color import _LUMA

_PLACE = "cuda"         # the only one whose memory Python can keep pictures in
_BLUR = 7               # see TemporalDenoiser
_TRIES = 4              # frames that go through both
_SLOWER = 1.25          # the card may take this much longer, because it leaves the processor free for other steps
_SPARE = 1.5            # gigabytes of the card's memory to leave alone
_PICTURES = 14          # that the largest graph holds at once, as 32-bit numbers


# --- The graphs ----------------------------------------------------------------------------

def _moved(g: networks._MotionGraph, x: str, flow: str, height: int, width: int) -> str:
    """``x`` pulled into place along a small flow, whose values are in pixels of the large picture."""
    small = g.op("Resize", flow, "", "", g.ints(1, 2, height, width), mode="linear", coordinate_transformation_mode="half_pixel")
    return g.warp(x, small, height, width, "border", mode="bicubic")


def flicker_graph(height: int, width: int, small: tuple[int, int], bits: int) -> bytes:
    """The second half of ``FlickerReducer``."""
    g = networks._MotionGraph(False)
    now, old = g.picture("frame", bits), g.picture("previous", bits)
    old = _moved(g, old, "flow", height, width)
    pool = dict(kernel_shape=[5, 5], pads=[2] * 4, strides=[1, 1])
    high, low = g.op("MaxPool", now, **pool), g.op("Neg", g.op("MaxPool", g.op("Neg", now), **pool))
    old = g.op("Min", g.op("Max", old, low), high)
    weight = g.op("Resize", "weight", "", "", g.ints(1, 1, height, width), mode="linear", coordinate_transformation_mode="half_pixel")
    g.to_picture(g.op("Add", now, g.op("Mul", g.op("Sub", old, now), weight)), "result", bits)
    frame, kind = [1, height, width, 3 * bits // 8], networks.TensorProto
    return networks._finish(g, [("frame", kind.UINT8, frame), ("previous", kind.UINT8, frame), ("flow", kind.FLOAT, [1, 2, *small]),
                                ("weight", kind.FLOAT, [1, 1, *small])], [("result", kind.UINT8, frame)])


def denoise_graph(height: int, width: int, small: tuple[int, int], bits: int, count: int, strength: float) -> bytes:
    """``TemporalDenoiser._merge`` for ``count`` neighbours, which has to be an even number."""
    g = networks._MotionGraph(False)
    now, one = g.picture("frame", bits), g.f32(1)
    aligned, gaps, typical = [], [], []
    seen = len(range(0, height, 4)) * len(range(0, width, 4))
    place = 0.4 * (seen - 1)
    first, part = int(place), place - int(place)
    for i in range(count):
        moved = g.op("Clip", _moved(g, g.picture(f"other{i}", bits), f"flow{i}", height, width), g.f32(0), one)
        gap = g.op("ReduceMean", g.op("Abs", g.op("Sub", now, moved)), axes=[1], keepdims=1)
        gap = g.op("Mul", gap, g.f32(255))
        gap = g.op("AveragePool", g.op("Pad", gap, g.ints(0, 0, *[_BLUR // 2] * 2, 0, 0, *[_BLUR // 2] * 2), mode="reflect"),
                   kernel_shape=[_BLUR, _BLUR], strides=[1, 1])
        some = g.op("Reshape", g.op("Slice", gap, g.ints(0, 0), g.ints(height, width), g.ints(2, 3), g.ints(4, 4)), g.ints(-1))
        g.op_named("TopK", f"least{i}", some, g.ints(first + 2), axis=0, largest=0, sorted=1)
        g.nodes[-1].output.append(f"which{i}")
        ends = g.cut(f"least{i}", 0, first, first + 2)
        typical.append(g.op("ReduceSum", g.op("Mul", ends, g.f32([1 - part, part])), g.ints(0), keepdims=1))
        aligned.append(moved), gaps.append(gap)
    g.op_named("TopK", "ordered", g.op("Concat", *typical, axis=0), g.ints(count), axis=0, largest=0, sorted=1)
    g.nodes[-1].output.append("order")
    median = g.op("ReduceMean", g.cut("ordered", 0, count // 2 - 1, count // 2 + 1), axes=[0], keepdims=1)
    full = g.op("Mul", g.op("Max", g.op("Min", median, "limit"), g.f32(0.3)), g.f32(1 + 0.5 * strength))
    none = g.op("Mul", full, g.f32(1.4 + 0.8 * strength))
    width_ = g.op("Sub", none, full)
    result, total = now, one
    for moved, gap in zip(aligned, gaps):
        weight = g.op("Mul", g.op("Clip", g.op("Div", g.op("Sub", none, gap), width_), g.f32(0), one), g.f32(min(1.0, 0.4 + strength)))
        result, total = g.op("Add", result, g.op("Mul", moved, weight)), g.op("Add", total, weight)
    g.to_picture(g.op("Div", result, total), "result", bits)
    frame, kind = [1, height, width, 3 * bits // 8], networks.TensorProto
    return networks._finish(g, [("frame", kind.UINT8, frame), ("limit", kind.FLOAT, [1]),
                                *((f"other{i}", kind.UINT8, frame) for i in range(count)),
                                *((f"flow{i}", kind.FLOAT, [1, 2, *small]) for i in range(count))], [("result", kind.UINT8, frame)])


def color_graph(height: int, width: int) -> bytes:
    """The curves of ``ColorGrade`` and ``_saturate``, for 16-bit pictures. ``amounts`` are manual, boost and reds."""
    g = networks._MotionGraph(False)
    whole = g.op("Cast", g.frame("frame", 16), to=networks.TensorProto.INT32)
    channels = [g.op("Gather", g.op("Reshape", g.cut("curves", 0, c, c + 1), g.ints(-1)), g.cut(whole, 3, c, c + 1), axis=0) for c in range(3)]
    red, green, blue = channels
    amount = [g.cut("amounts", 0, i, i + 1) for i in range(3)]
    zero, one, tiny = g.f32(0), g.f32(1), g.f32(1e-6)
    luma = g.op("Add", g.op("Add", g.op("Mul", red, g.f32(_LUMA[0])), g.op("Mul", green, g.f32(_LUMA[1]))), g.op("Mul", blue, g.f32(_LUMA[2])))
    high, low = g.op("Max", red, green, blue), g.op("Min", red, green, blue)
    vivid = g.op("Div", g.op("Sub", high, low), g.op("Max", high, one))
    factor = g.op("Add", g.op("Add", one, g.op("Min", amount[0], zero)), g.op("Mul", amount[1], g.op("Sub", one, vivid)))
    # The same as ``_redness``.
    other = g.op("Min", green, blue)
    spread = g.op("Max", g.op("Sub", red, other), tiny)
    hue = g.op("Div", g.op("Sub", green, blue), spread)
    near = g.op("Clip", g.op("Sub", g.f32(1.5), g.op("Mul", g.op("Abs", g.op("Add", hue, g.f32(0.02))), g.f32(3.6))), zero, one)
    colored = g.op("Clip", g.op("Mul", g.op("Sub", g.op("Div", spread, g.op("Max", red, tiny)), g.f32(0.08)), g.f32(6)), zero, one)
    is_red = g.op("Cast", g.op("GreaterOrEqual", red, g.op("Max", green, blue)), to=networks.TensorProto.FLOAT)
    redness = g.op("Mul", g.op("Mul", near, colored), is_red)
    factor = g.op("Mul", factor, g.op("Add", one, g.op("Mul", g.op("Mul", amount[2], g.f32(0.9)), redness)))
    keep = g.op("Mul", luma, g.op("Sub", one, factor))
    result = g.op("Concat", *(g.op("Add", g.op("Mul", c, factor), keep) for c in channels), axis=3)
    g.to_frame(g.op("Round", g.op("Clip", result, zero, g.f32(65535))), "result", 16)
    frame, kind = [1, height, width, 6], networks.TensorProto
    return networks._finish(g, [("frame", kind.UINT8, frame), ("curves", kind.FLOAT, [3, 65536]), ("amounts", kind.FLOAT, [3])],
                            [("result", kind.UINT8, frame)])


# --- Running them --------------------------------------------------------------------------

class _Card:
    """A graph on the graphics card, opened for the first picture that comes."""

    def __init__(self, place: str = _PLACE):
        self.place = place
        self._session = None

    def run(self, build: Callable[[], bytes], keep: bool = False, **inputs):
        """The result, and with ``keep`` also as it is on the card. Inputs may be on the card already."""
        if self._session is None:
            self._session = engine.open_session(build(), self.place, save_memory=True)
        binding = self._session.io_binding()
        for name, value in inputs.items():
            if isinstance(value, np.ndarray):
                binding.bind_cpu_input(name, value)
            else:
                binding.bind_ortvalue_input(name, value)
        binding.bind_output("result", self.place if keep else "cpu")
        self._session.run_with_iobinding(binding)
        result = binding.get_outputs()[0]
        picture = models.from_bytes(result.numpy())[0]
        return (picture, result) if keep else picture

    def send(self, frame: np.ndarray):
        return engine.ort.OrtValue.ortvalue_from_numpy(_batch(frame), self.place, 0)


def _batch(frame: np.ndarray) -> np.ndarray:
    return models.as_bytes(np.ascontiguousarray(frame))[None]


def _map(values: np.ndarray) -> np.ndarray:
    """A small map with one or two values per pixel, with those first."""
    values = values.astype(np.float32, copy=False)
    return np.ascontiguousarray(values[None, None] if values.ndim == 2 else values.transpose(2, 0, 1)[None])


def available(device: str = "auto") -> bool:
    return os.environ.get("UPRES_CARD_STEPS") != "0" and device in ("auto", _PLACE) and any(d["id"] == _PLACE for d in engine.available_devices())


def _room_for(shape: tuple) -> bool:
    """Whether enough memory is free. Without it, Windows does not fail. It gets very slow."""
    memory = engine.graphics_memory()
    return memory is None or memory[1] - memory[0] >= _SPARE + shape[0] * shape[1] * 3 * 4 * _PICTURES / 1e9


def alike(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two versions of a picture look the same. The processor places pixels a little less exactly."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    level = 1.0 if a.dtype == np.uint8 else 257.0
    gap = cv2.absdiff(a[::2, ::2], b[::2, ::2]).astype(np.float32) / level
    return bool(gap.mean() < 0.6 and (gap > 12).mean() < 0.002)


class _Choice:
    """Decides during the first frames whether a step stays on the processor."""

    name = ""
    at_once = 1.0       # how many frames the processor gets done in the time that one takes

    def __init__(self, device: str = "auto", place: str = _PLACE):
        self.card = _Card(place) if place != _PLACE or available(device) else None
        self._times: tuple[list, list] = [], []
        self._lock = threading.Lock()
        self.decided = self.card is None

    def _give_up(self, why: str):
        self.card, self.decided = None, True
        print(f"{self.name} stays on the processor: {why}", file=sys.stderr)

    def run(self, shape: tuple, on_processor: Callable[[], np.ndarray], on_card: Callable[[_Card], np.ndarray]) -> np.ndarray:
        """The result of one of them, or of both while that is being decided."""
        if self.decided and self.card is None:
            return on_processor()
        with self._lock:     # one at a time, because they share the card's memory
            if self.card and self.card.place == _PLACE and not self._times[0] and not _room_for(shape):
                self._give_up("too little graphics memory is free")
            if self.card:
                try:
                    began = time.perf_counter()
                    quick = on_card(self.card)
                    took = time.perf_counter() - began
                    if self.decided:
                        return quick
                except Exception as e:  # ONNX Runtime raises many unrelated exception types
                    self._give_up(str(e)[:300])
                else:
                    began = time.perf_counter()
                    sure = on_processor()
                    self._times[0].append(time.perf_counter() - began), self._times[1].append(took)
                    if not alike(sure, quick):
                        self._give_up("the picture was different")
                    elif len(self._times[0]) >= _TRIES:
                        slow, fast = min(self._times[0][1:]) / self.at_once, min(self._times[1][1:])    # the first time includes setting up
                        if fast > _SLOWER * slow:
                            self._give_up(f"{fast * 1000:.0f} ms on the card, {slow * 1000:.0f} ms on the processor")
                        else:
                            self.decided = True
                            print(f"{self.name} runs on the graphics card: {fast * 1000:.0f} ms, {slow * 1000:.0f} ms on the processor", file=sys.stderr)
                    return sure
        return on_processor()


class Flicker(_Choice):
    name = "Flicker reduction"
    _last: tuple | None = None      # the newest result, and the same on the card

    def __call__(self, on_processor, frame: np.ndarray, previous: np.ndarray, flow: np.ndarray, weight: np.ndarray) -> np.ndarray:
        def on_card(card: _Card) -> np.ndarray:
            old = self._last[1] if self._last and self._last[0] is previous else _batch(previous)
            result, there = card.run(lambda: flicker_graph(*frame.shape[:2], weight.shape, 8 * frame.itemsize), keep=True,
                                     frame=_batch(frame), previous=old, flow=_map(flow), weight=_map(weight))
            self._last = result, there
            return result

        return self.run(frame.shape, on_processor, on_card)


class Denoise(_Choice):
    name = "Noise reduction"

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.at_once = max(1.0, (os.cpu_count() or 1) / 4)
        self._sent: collections.OrderedDict = collections.OrderedDict()     # recent frames, so that each is sent only once

    def _on_card(self, card: _Card, frame: np.ndarray, most: int):
        if id(frame) not in self._sent:
            self._sent[id(frame)] = frame, card.send(frame)     # with the frame, so that nothing else gets its number
            while len(self._sent) > most:
                self._sent.popitem(last=False)
        self._sent.move_to_end(id(frame))
        return self._sent[id(frame)][1]

    def __call__(self, on_processor, frame: np.ndarray, others: list[np.ndarray], flows: list[np.ndarray], limit: float, strength: float) -> np.ndarray:
        def on_card(card: _Card) -> np.ndarray:
            count = len(others)
            most = 2 * count + 2        # frames finish a little out of order
            pictures = {f"other{i}": self._on_card(card, other, most) for i, other in enumerate(others)}
            maps = {f"flow{i}": _map(flow) for i, flow in enumerate(flows)}
            return card.run(lambda: denoise_graph(*frame.shape[:2], flows[0].shape[:2], 8 * frame.itemsize, count, strength),
                            frame=self._on_card(card, frame, most), limit=np.array([limit], np.float32), **pictures, **maps)

        return self.run(frame.shape, on_processor, on_card)


class Color(_Choice):
    name = "Color correction"

    def __call__(self, on_processor, frame: np.ndarray, curves: np.ndarray, manual: float, boost: float, reds: float) -> np.ndarray:
        def on_card(card: _Card) -> np.ndarray:
            return card.run(lambda: color_graph(*frame.shape[:2]), frame=_batch(frame), amounts=np.array([manual, boost, reds], np.float32),
                            curves=np.ascontiguousarray(curves[0].T, np.float32))

        return self.run(frame.shape, on_processor, on_card)
