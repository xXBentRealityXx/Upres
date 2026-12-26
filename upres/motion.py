"""Changes the frame rate by drawing new frames between the real ones."""

from __future__ import annotations

import math
import threading
from fractions import Fraction

import cv2
import numpy as np

from . import faster, models, networks
from .color import is_cut, layout
from .engine import first_working, open_session, reuse
from .temporal import resize

LONGEST = 1920      # motion is measured at this size at most


class Interpolator:
    """RIFE on one device, for one pair of picture sizes at a time."""

    def __init__(self, *, bits: int, device: str = "auto", progress=None):
        path = models.fetch(models.INTERPOLATION, progress)
        self._state = models.read_checkpoint(path)
        self._lock = threading.Lock()
        self._session = self._sizes = None
        self.bits = bits
        self.device = first_working(device, self._try)

    def _try(self, device: str) -> str:
        blank = np.zeros((64, 64, 3), np.uint8)
        self.device, self._sizes = device, None
        self(blank, blank, blank.astype(np.uint8 if self.bits == 8 else np.uint16),
             blank.astype(np.uint8 if self.bits == 8 else np.uint16), 0.5)
        return device

    def __call__(self, small_a, small_b, large_a, large_b, time: float) -> np.ndarray:
        sizes = (small_a.shape[:2], large_a.shape[:2])
        with self._lock:
            if sizes != self._sizes:
                self._session = None
                self._open(sizes)
            inputs = {"small_a": small_a[None], "small_b": small_b[None], "large_a": models.as_bytes(large_a[None]),
                      "large_b": models.as_bytes(large_b[None]), "time": np.array([time], np.float32)}
            try:
                return models.from_bytes(self._session.run(None, inputs)[0][0])
            except Exception as e:  # ONNX Runtime raises many unrelated exception types
                if not faster.distrust(e):
                    raise
                self._session = None
                self._open(sizes)
                return models.from_bytes(self._session.run(None, inputs)[0][0])

    def _open(self, sizes):
        self._session = open_session(networks.interpolation(self._state, *sizes, bits=self.bits), self.device,
                                     name=f"fps {self.bits}-bit", pixels=sizes[1][0] * sizes[1][1])
        self._sizes = sizes


def get_interpolator(bits: int, device: str, progress=None) -> Interpolator:
    return reuse(("interpolator", bits, device),
                 lambda: Interpolator(bits=bits, device=device, progress=progress), keep=1)


def target_rate(source: Fraction, wanted: str) -> Fraction:
    """``wanted`` is "source", a multiple such as "2x", or a number of frames per second."""
    if wanted == "source":
        return source
    if wanted.endswith("x"):
        return source * int(wanted[:-1])
    rate = Fraction(wanted)
    # Broadcast rates such as 23.976 pair up with 59.94 rather than 60.
    if source.denominator == 1001 and rate % 30 == 0:
        rate = rate * 1000 / 1001
    return rate


class Retimer:
    """Turns frames at one rate into frames at another.

    ``step`` is how far apart output frames are, counted in input frames. Frames are never
    mixed across a cut: the nearer one is repeated instead.
    """

    def __init__(self, step: Fraction, network: Interpolator | None, first: int = 0):
        """``first`` is the number of the first input frame that will be pushed."""
        self.step, self._network = step, network
        self._count, self._made = first, math.ceil(first / step)
        self._last = None

    @staticmethod
    def _small(frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        if max(height, width) > LONGEST:
            factor = LONGEST / max(height, width)
            frame = resize(frame, round(width * factor), round(height * factor))
        return cv2.convertScaleAbs(frame, alpha=1 / 257) if frame.dtype != np.uint8 else np.ascontiguousarray(frame)

    def push(self, source: np.ndarray, picture: np.ndarray, extra=None) -> list[tuple[np.ndarray, object]]:
        """Add a frame: the source it came from and the finished picture.

        Returns the (picture, extra) pairs that are now due. ``extra`` is passed through
        from the last real frame that is not in the future.
        """
        if self.step == 1:
            return [(picture, extra)]
        now = (self._small(source), np.ascontiguousarray(picture), layout(source), extra)
        out, before = [], self._last
        while (position := self._made * self.step) <= self._count:
            if position == self._count:
                out.append((picture, extra))
            else:
                out.append((self._between(before, now, float(position - (self._count - 1))), before[3]))
            self._made += 1
        self._last, self._count = now, self._count + 1
        return out

    def _between(self, a, b, time: float) -> np.ndarray:
        if self._network is None or is_cut(a[2], b[2]) or np.array_equal(a[0], b[0]):
            return a[1] if time < 0.5 else b[1]
        return self._network(a[0], b[0], a[1], b[1], time)

    def flush(self) -> list[tuple[np.ndarray, object]]:
        """Hold the last frame until the video's real end."""
        out = []
        while self._last and self.step != 1 and self._made * self.step < self._count:
            out.append((self._last[1], self._last[3]))
            self._made += 1
        return out
