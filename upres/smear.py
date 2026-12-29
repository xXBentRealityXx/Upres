"""Undoes what a camera's own noise reduction does to things that move.

Phones blend every frame with the finished one before it, where the two differ little. That takes
noise away, but whatever moves in front of something similar leaves a faint trail. The finished
frame before is part of the video, so the blending can be turned around: only its strength, and
how different things have to be to be left alone, must be known.

Those are found by trying. A film that was filmed off a screen follows a rhythm (see rhythm.py),
and trails break it. With the right numbers, the rhythm explains more of what happens.

A shaking camera or one that changes its exposure disturbs the rhythm as well, and hides that. So
there is a second way, which only tells that there is a smear: trails come from the frame before
and never from the one after it. If taking away the one before works better than taking away the
one after, time after time, something was blended, and a careful guess is better than nothing.
"""

from __future__ import annotations

import collections
import functools
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .temporal import _peak, _to_integer

_STRENGTHS = 0.2, 0.32, 0.45, 0.58
_LIMITS = 14 / 255, 20 / 255, 28 / 255, 42 / 255
_BANDS = 8                  # as in rhythm.py
_FEWEST = 20                # frames
_CLEAR, _GONE = 0.93, 0.98  # how much of what the rhythm does not explain must be left, to believe in a smear, or not any more
_PROBE = 0.45, 28 / 255     # shows the difference between the frames before and after best
_LOOKS, _MEMORY = 8, 40     # how often that is tried before it is believed, and how many tries count
_LOPSIDED, _EVEN = -0.07, -0.02     # how much better the one before must work, as a logarithm, and when it does not any more
_STEADY = 2.2               # and that in standard errors
_SMALL = 480                # differences are judged at this width


@functools.lru_cache(32)
def _table(strength: float, limit: float) -> np.ndarray:
    """What was kept of the frame before, for each difference that can be seen afterwards."""
    real = np.linspace(0, 1, 4096)
    kept = strength * np.exp(-(real / limit) ** 2)
    seen = np.maximum.accumulate(real * (1 - kept))
    return np.interp(np.linspace(0, 1, 1024), seen, kept).astype(np.float32)


@dataclass(frozen=True)
class Smear:
    strength: float         # what is kept of the frame before where nothing changes
    limit: float            # at this difference, it is a third of that

    def undo(self, frame: np.ndarray, before: np.ndarray) -> np.ndarray:
        """``frame`` without the part of ``before``. Both are as they came."""
        height, width = frame.shape[:2]
        if frame.ndim == 2:                     # small pictures from 0 to 1, where noise plays no role
            kept = self._kept(cv2.GaussianBlur(cv2.absdiff(frame, before), (0, 0), 1.1))
            return (frame - kept * before) / (1 - kept)
        now, last = (cv2.multiply(f, 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_32F) for f in (frame, before))
        gap = cv2.absdiff(*(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (now, last)))
        if width > _SMALL:
            gap = cv2.resize(gap, (_SMALL, max(16, round(height * _SMALL / width))), interpolation=cv2.INTER_AREA)
        gap = cv2.GaussianBlur(gap, (0, 0), 3 * gap.shape[1] / 640)
        kept = self._kept(gap) * (gap ** 2 / (gap ** 2 + (2.5 / 255) ** 2))       # what stands still only has less noise
        if width > _SMALL:
            kept = cv2.resize(kept, (width, height), interpolation=cv2.INTER_LINEAR)
        more = cv2.merge([kept / (1 - kept)] * 3)
        return _to_integer(cv2.multiply(cv2.add(now, cv2.multiply(cv2.subtract(now, last), more)), _peak(frame)), frame.dtype)

    def _kept(self, gap: np.ndarray) -> np.ndarray:
        return _table(self.strength, self.limit)[np.minimum(gap * 1023 + 0.5, 1023).astype(np.int32)]


def _changes(pictures: np.ndarray, linear: bool, usual: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The products of all pairs of pictures, where every place counts the same however much it changes."""
    calm = np.stack([cv2.GaussianBlur(p, (0, 0), 1.2)[::2, ::2] for p in pictures])
    if linear:
        calm = np.maximum(calm, 0) ** 2.2
    calm = calm.reshape(len(calm), _BANDS, -1)
    calm = calm - calm.mean(axis=0)
    if usual is None:
        usual = (calm ** 2).sum(axis=0)
    least = len(calm) * (0.003) ** 2
    calm = calm * ((usual > 4 * least) / np.sqrt(usual + least)).astype(np.float32)
    return np.einsum("ibk,jbk->bij", calm, calm, optimize=True).astype(np.float64), usual


_GUESS = Smear(0.32, 28 / 255)


class Finder:
    """Finds the smear of a recording. Cameras hardly change that, so it is looked at now and then."""

    def __init__(self):
        self.found: Smear | None = None
        self._exact: Smear | None = None                # what the first way says
        self._guessed = False                           # and whether the second one says that there is one
        self._choices = [Smear(s, l) for s in _STRENGTHS for l in _LIMITS]
        self._left = np.zeros(len(self._choices))       # how much the rhythm does not explain with each, as a logarithm
        self._weight, self._calls = 0.0, 0
        self._sides: collections.deque = collections.deque(maxlen=_MEMORY)

    def look(self, known, linear: bool, unexplained: Callable[[np.ndarray, np.ndarray], float],
             shortly: Callable[[np.ndarray, np.ndarray], float]) -> Smear | None:
        """``known`` holds (number, small picture) of the latest frames, and ``unexplained`` judges products
        of such. ``shortly`` does so too, a few frames at a time."""
        self._calls += 1
        exactly = self._calls % 3 == 1 if self._weight < 2.5 else self._calls % 60 == 0
        roughly = self._calls % 3 == 2 if len(self._sides) < 3 * _LOOKS else self._calls % 30 == 0
        if not (exactly or roughly) or len(known) < _FEWEST:
            return self.found
        numbers, pictures = np.array([n for n, _p in known])[1:], [p for _n, p in known]
        products, usual = _changes(np.stack(pictures[1:]), linear)
        if (usual > 4 * len(numbers) * 0.003 ** 2).mean() < 0.1:        # hardly anything moves
            return self.found
        if roughly:
            self._sides.append(self._lopsided(pictures, numbers, linear, usual, shortly))
        if exactly:
            self._try_all(pictures, numbers, linear, products, usual, unexplained)
        if not self._exact:
            self._guessed = self._blended()
        self.found = self._exact or (_GUESS if self._guessed else None)
        return self.found

    def _try_all(self, pictures, numbers, linear: bool, products: np.ndarray, usual: np.ndarray, unexplained):
        plain = unexplained(products, numbers)
        left = []
        for choice in self._choices:
            undone = np.stack([choice.undo(now, last) for last, now in zip(pictures, pictures[1:])])
            left.append(np.log(max(unexplained(_changes(undone, linear, usual)[0], numbers), 1e-9) / max(plain, 1e-9)))
        memory = 0.75 if self._weight < 2.5 else 0.9
        self._left = memory * self._left + np.array(left)
        self._weight = memory * self._weight + 1
        average = self._left / self._weight
        best = int(average.argmin())
        now = average[self._choices.index(self._exact)] if self._exact else 0.0
        if average[best] > np.log(_GONE if self._exact else _CLEAR):
            self._exact = None
        elif not self._exact or average[best] < now - 0.03:
            self._exact = self._choices[best]

    @staticmethod
    def _lopsided(pictures: list[np.ndarray], numbers: np.ndarray, linear: bool, usual: np.ndarray, shortly) -> float:
        """Below 0 if taking away the frame before leaves less to explain than taking away the one after."""
        probe, middle = Smear(*_PROBE), pictures[1:-1]
        left = [shortly(_changes(np.stack([probe.undo(now, other) for now, other in zip(middle, others)]), linear, usual)[0], numbers[:-1])
                for others in (pictures, pictures[2:])]
        return float(np.log(max(left[0], 1e-9) / max(left[1], 1e-9)))

    def _blended(self) -> bool:
        if len(self._sides) < _LOOKS:
            return self._guessed
        sides = np.array(self._sides)
        if self._guessed:
            return sides.mean() < _EVEN
        return sides.mean() < _LOPSIDED and sides.mean() < -_STEADY * sides.std(ddof=1) / len(sides) ** 0.5
