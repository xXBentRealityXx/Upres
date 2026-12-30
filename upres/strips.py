"""Works on a picture in strips, several at once.

A 4K picture is far larger than the memory inside a processor. Doing one step after the other to all of
it means waiting for main memory each time. A strip stays inside from the first step to the last.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import cv2
import numpy as np

_BYTES = 750_000        # of an RGB picture in one strip
_pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1), "strips")


def cut(shape: tuple, itemsize: int = 1) -> list[tuple[int, int]]:
    """The first row and the one after the last of every strip."""
    rows = max(16, round(_BYTES / (shape[1] * 3 * itemsize)))
    return [(top, min(shape[0], top + rows)) for top in range(0, shape[0], rows)]


def each(shape: tuple, itemsize: int, work: Callable[[int, int], None]):
    """Call ``work(top, bottom)`` for all strips. It may not call this again."""
    list(_pool.map(lambda strip: work(*strip), cut(shape, itemsize)))


class Enlarged:
    """A small map with one or two values per pixel, enlarged smoothly and row by row when needed. The same as ``cv2.resize``."""

    def __init__(self, small: np.ndarray, width: int, height: int):
        self._height, self._same = height, small.shape[0] == height
        self._wide = small if small.shape[1] == width else cv2.resize(small, (width, small.shape[0]), interpolation=cv2.INTER_LINEAR)

    def rows(self, top: int, bottom: int) -> np.ndarray:
        if self._same:
            return self._wide[top:bottom]
        last = len(self._wide) - 1
        at = (np.arange(top, bottom, dtype=np.float32) + 0.5) * ((last + 1) / self._height) - 0.5
        first = np.floor(at).astype(int)
        part = (at - first).astype(np.float32)
        out = np.empty((bottom - top, *self._wide.shape[1:]), np.float32)
        for row, (a, t) in enumerate(zip(first, part)):
            cv2.addWeighted(self._wide[min(max(a, 0), last)], 1.0 - float(t), self._wide[min(max(a + 1, 0), last)], float(t), 0, dst=out[row])
        return out
