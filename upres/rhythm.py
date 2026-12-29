"""Finds out how a film was mixed when it was filmed off a screen, or converted between frame rates.

A film with 24 frames per second and a camera with 30 are never in step. So most frames show the
end of one film frame and the start of the next, in shares that repeat like a rhythm. A few
numbers describe it: when a film frame starts, how long the camera collects light for a frame,
and how much later it reads the bottom of the picture than the top.

All of that can be measured. Five frames show only four film frames, so for the right numbers one
of the five follows from the others. For wrong numbers it does not. What moves, how fast, how
blurred and in which scene makes no difference, because nothing is recognised in the picture.
"""

from __future__ import annotations

import collections
import functools
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import smear

SPAN = 30                       # frames that are looked at together
FEWEST = 12
_FEW = 12                       # frames in which the exposure hardly changes
BANDS = 8                       # the picture is measured in this many strips, from top to bottom
_FILMS = (24.0, 25.0)           # frame rates that things are made in
_SHORTEST = 0.25                # exposure. Smooth motion can look like a shorter one, and that mixes few frames anyway.
_NOISE = 0.004                  # its strength next to that of the picture, squared
_LITTLE = 3e-5                  # the same for pictures that were smoothed
_PHASE = 0.05
_EXPOSURES = np.array([0.05, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
_ROLLS = np.arange(-10, 11) / 10
_FIND, _KEEP = 0.3, 0.55        # how much worse other numbers must be, to believe these at first and later on
_SAME = 1e3
_SURE, _MAYBE = (1.0, 0.001), (1.3, 0.02)      # how much worse a rhythm may fit than the best one
_HEIGHTS = (np.arange(BANDS) + 0.5) / BANDS - 0.5


@dataclass(frozen=True)
class Rhythm:
    """``phase`` is where frame number 0 begins, in film frames. ``exposure`` and ``roll`` are parts of a frame of the video."""
    pulldown: bool              # a screen with 60 pictures per second shows film frames for 2 and 3 of them in turn
    rate: float                 # film frames per frame
    phase: float
    exposure: float
    roll: float
    linear: bool = False        # light was mixed, and not the numbers that stand for it

    def shares(self, numbers: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """How much of each film frame the frames with these ``numbers`` hold, as [height, frame, film frame].

        ``heights`` go from -0.5 at the top of the picture to 0.5.
        """
        begin = self.phase + self.rate * (np.asarray(numbers)[None] + self.roll * np.asarray(heights)[:, None])
        base = 2 * np.floor(begin.min() / 2)
        return _shares(self.pulldown, begin - base, self.exposure * self.rate)


def _shares(pulldown: bool, begin: np.ndarray, length: float) -> np.ndarray:
    length = max(length, 1e-3)
    starts = np.arange(int(np.ceil(begin.max() + length)) + 3, dtype=float)
    if pulldown:
        starts[1::2] -= 0.2
    share = np.minimum(begin[..., None] + length, starts[1:]) - np.maximum(begin[..., None], starts[:-1])
    return np.maximum(share, 0) / length


def _surprise(shares: np.ndarray, noise: float = _NOISE) -> np.ndarray:
    """A matrix that tells how unexpected frames are if they hold these ``shares``."""
    return _surprise_of(shares @ np.swapaxes(shares, -1, -2), noise)


def _surprise_of(common: np.ndarray, noise: float = _NOISE) -> np.ndarray:
    return noise * np.linalg.inv(noise * np.eye(common.shape[-1]) + common + _SAME)


@functools.lru_cache(64)
def _table(pulldown: bool, rate: float, count: int, noise: float = _NOISE) -> np.ndarray:
    """``_surprise`` for all exposures and phases."""
    phases = np.arange(0, 2 if pulldown else 1, _PHASE)
    begin = phases[:, None] + rate * np.arange(count)
    return np.stack([_surprise(_shares(pulldown, begin, e * rate), noise) for e in _EXPOSURES]).reshape(len(_EXPOSURES), len(phases), -1).astype(np.float32)


def possible(fps: float) -> list[tuple[bool, float]]:
    """The rhythms that can be told apart at this frame rate, as (pulldown, rate)."""
    out = []
    for film in _FILMS:
        rate = round(film / round(fps), 5) if fps > 0 else 1
        if 0.3 < rate < 0.9 and rate != 0.5:      # every second frame between its neighbours, that can be smooth motion
            out += [(False, rate)] + [(True, rate)] * (film == 24)
    return out


class Finder:
    """Gets every frame in order and says what the rhythm is around one of them."""

    def __init__(self, fps: float):
        self._kinds = possible(fps)
        self.active = bool(self._kinds)
        self._known: collections.deque = collections.deque(maxlen=SPAN)      # (number, picture as numbers, picture as light)
        self._products = np.zeros((2, BANDS, SPAN, SPAN), np.float32)        # of all pairs, at number % SPAN
        self._found: Rhythm | None = None
        self._hopeful: Rhythm | None = None
        self._latest: Rhythm | None = None      # what ``check`` found last
        self._raw: collections.deque = collections.deque(maxlen=SPAN + 1)    # (number, picture) as they came
        self._smears = smear.Finder()

    @property
    def smear(self) -> smear.Smear | None:
        """What the camera's own noise reduction did, if it did anything."""
        return self._smears.found

    @staticmethod
    def small(light: np.ndarray) -> np.ndarray:
        """What ``push`` needs, from a picture with brightness from 0 to 1."""
        return cv2.resize(light, (240, 17 * BANDS), interpolation=cv2.INTER_AREA)

    def push(self, number: int, picture: np.ndarray):
        before = self._raw[-1][1] if self._raw else picture
        self._raw.append((number, picture))
        self._add(number, picture, before)

    def _add(self, number: int, picture: np.ndarray, before: np.ndarray):
        if self.smear:
            picture = self.smear.undo(picture, before)
        small = np.stack([picture, np.maximum(picture, 0) ** 2.2]).reshape(2, BANDS, -1).astype(np.float32)
        self._known.append((number, small))
        for other, picture in self._known:
            product = np.einsum("wbk,wbk->wb", small, picture)
            self._products[:, :, number % SPAN, other % SPAN] = self._products[:, :, other % SPAN, number % SPAN] = product

    def look(self) -> Rhythm | None:
        """The rhythm of the last frames, or None if there is none."""
        found, before = self._look(), self.smear
        if found and self._smears.look(self._raw, found.linear, lambda grams, numbers: self._unexplained(found, grams, numbers),
                                        lambda grams, numbers: self._shortly(found, grams, numbers)) != before:
            raw = list(self._raw)
            self._known.clear()
            for (_n, last), (number, picture) in zip(raw, raw[1:]):
                self._add(number, picture, last)
            found = self._look()
        return found if found and found.exposure >= _SHORTEST else None

    def _unexplained(self, found: Rhythm, products: np.ndarray, numbers: np.ndarray) -> float:
        """How much of what changes does not follow from the rhythm, at best."""
        rhythm = self._refine(found, products, numbers, noise=_LITTLE)
        return float((_surprise(rhythm.shares(numbers, _HEIGHTS), _LITTLE) * products).sum())

    def _shortly(self, found: Rhythm, products: np.ndarray, numbers: np.ndarray) -> float:
        """The same for a few frames at a time, as the exposure can change."""
        left = 0.0
        for start in range(0, len(numbers) - _FEW + 1, _FEW // 2):
            few, part = numbers[start:start + _FEW], products[:, start:start + _FEW, start:start + _FEW]
            part = part - part.mean(1, keepdims=True)
            part -= part.mean(2, keepdims=True)
            fits, first = self._local(part, found, int(few[0]), _LITTLE)
            exposure, phase = np.unravel_index(fits.argmin(), fits.shape)
            rhythm = replace(found, exposure=float(_EXPOSURES[exposure]), phase=float((first + phase * _PHASE) % 2))
            rhythm = self._refine(rhythm, part, few, ("phase", "exposure"), _LITTLE)
            left += float((_surprise(rhythm.shares(few, _HEIGHTS), _LITTLE) * part).sum())
        return left

    def _look(self) -> Rhythm | None:
        count = len(self._known)
        if not self.active or count < FEWEST:
            return self._found
        first = self._known[0][0]
        order = (first + np.arange(count)) % SPAN
        products = self._products[:, :, order[:, None], order[None]].astype(np.float64)
        # Only changes count.
        products -= products.mean(2, keepdims=True)
        products -= products.mean(3, keepdims=True)
        if np.trace(products[0].sum(0)) < 1e-6 * count * BANDS * small_size():
            return self._found
        best, clear = None, 1.0
        for linear in (False, True):
            for pulldown, rate in self._kinds:
                rhythm, left = self._search(products[int(linear)], pulldown, rate, count)
                old = self._found
                if left * (0.8 if old and (old.pulldown, old.rate, old.linear) == (pulldown, rate, linear) else 1) < clear:
                    best, clear = replace(rhythm, linear=linear), left
        if best is None or clear > _KEEP:
            self._hopeful = None
            return self._found
        best = self._refine(best, products[int(best.linear)])
        best = replace(best, phase=(best.phase - first * best.rate) % 2)
        alike = [old is not None and self._alike(best, old, first + count // 2) for old in (self._found, self._hopeful)]
        if clear < _FIND and (alike[1] or clear < 0.6 * _FIND) or alike[0]:
            if alike[0]:        # these hardly change, but some scenes show them badly
                old, weight = self._found, 0.3 if clear < _FIND else 0.1
                exposure = old.exposure + (best.exposure - old.exposure) * weight
                best = replace(best, exposure=exposure, roll=old.roll + (best.roll - old.roll) * weight,
                               phase=(best.phase + best.rate * (best.exposure - exposure) / 2) % 2)
            self._found, self._hopeful = best, best
        else:
            self._hopeful = best if clear < _FIND else None
            if clear < _FIND:       # it changed, so the old one is wrong
                self._found = None
        return self._found

    def check(self, found: Rhythm, number: int) -> tuple[Rhythm, range] | None:
        """Whether a rhythm holds right here, as a dropped frame shifts all that follows.

        Returns the rhythm for this frame and the frames around it that keep to it, or None.
        """
        known = range(self._known[0][0], self._known[-1][0] + 1)
        best, clear, fallback = None, 0.35, None
        # Cameras also change the exposure. What fits the frame before is likely to fit this one.
        likely = [found]
        if self._latest and (self._latest.pulldown, self._latest.rate, self._latest.linear) == (found.pulldown, found.rate, found.linear):
            likely.append(self._latest)
        for before, after in ((5, 5), (9, 1), (1, 9)):
            numbers = np.arange(max(known.start, number - before), min(known.stop, number + after + 1))
            if len(numbers) < 9:
                continue
            at = numbers % SPAN
            products = self._products[int(found.linear)][:, at[:, None], at[None]].astype(np.float64)
            products -= products.mean(1, keepdims=True)
            products -= products.mean(2, keepdims=True)
            around = range(int(numbers[0]), int(numbers[-1]) + 1)
            left, start = self._local(products, found, int(numbers[0]))
            least, middle = float(left.min()), float(np.median(left))
            for rhythm in likely:
                usual = float((_surprise(rhythm.shares(numbers, _HEIGHTS)) * products).sum())
                if usual <= _SURE[0] * least + _SURE[1] * middle:
                    self._latest = rhythm
                    return rhythm, around
                if fallback is None and usual <= _MAYBE[0] * least + _MAYBE[1] * middle:
                    fallback = rhythm, around
            if least / middle < clear:
                exposure, phase = np.unravel_index(left.argmin(), left.shape)
                other = replace(found, exposure=float(_EXPOSURES[exposure]), phase=float((start + phase * _PHASE) % 2))
                best, clear = (self._refine(other, products, numbers, ("phase", "exposure")), around), least / middle
        best = best or fallback
        self._latest = best[0] if best else None
        return best

    @staticmethod
    def _local(products: np.ndarray, found: Rhythm, first: int, noise: float = _NOISE) -> tuple[np.ndarray, float]:
        """How unexpected a few frames are, as [exposure, phase], and what the first phase stands for."""
        table = _table(found.pulldown, found.rate, products.shape[-1], noise)
        left = np.einsum("epk,bk->bep", table, products.reshape(BANDS, -1).astype(np.float32), optimize=True)
        total = np.zeros(left.shape[1:])
        for band, shift in enumerate(found.roll * found.rate * _HEIGHTS / _PHASE):
            whole = int(np.floor(shift))
            total += (1 - shift + whole) * np.roll(left[band], -whole, 1) + (shift - whole) * np.roll(left[band], -whole - 1, 1)
        return total, -first * found.rate

    @staticmethod
    def _alike(a: Rhythm, b: Rhythm, number: int) -> bool:
        if (a.pulldown, a.rate) != (b.pulldown, b.rate):
            return False
        round_ = 2 if a.pulldown else 1
        gap = ((a.phase + a.rate * a.exposure / 2) - (b.phase + b.rate * b.exposure / 2) + round_ / 2) % round_ - round_ / 2
        return abs(gap) < 0.15

    def _search(self, products: np.ndarray, pulldown: bool, rate: float, count: int) -> tuple[Rhythm, float]:
        table = _table(pulldown, rate, count)
        left = np.einsum("epk,bk->bep", table, products.reshape(BANDS, -1).astype(np.float32), optimize=True)
        phases = left.shape[2]
        total = np.zeros((len(_ROLLS), *left.shape[1:]))
        for i, roll in enumerate(_ROLLS):
            for band, shift in enumerate(roll * rate * _HEIGHTS / _PHASE):
                whole = int(np.floor(shift))
                total[i] += (1 - shift + whole) * np.roll(left[band], -whole, 1) + (shift - whole) * np.roll(left[band], -whole - 1, 1)
        at = np.unravel_index(total.argmin(), total.shape)
        clear = float(total[at] / np.median(total[at[0], at[1]]))
        return Rhythm(pulldown, rate, at[2] * _PHASE, float(_EXPOSURES[at[1]]), float(_ROLLS[at[0]])), clear

    @staticmethod
    def _refine(rhythm: Rhythm, products: np.ndarray, numbers: np.ndarray | None = None,
                names: tuple = ("phase", "exposure", "roll"), noise: float = _NOISE) -> Rhythm:
        numbers = np.arange(products.shape[-1]) if numbers is None else numbers

        def left(r: Rhythm) -> float:
            return float((_surprise(r.shares(numbers, _HEIGHTS), noise) * products).sum())

        best = left(rhythm)
        steps = {"phase": 0.025, "exposure": 0.05, "roll": 0.05}
        for _ in range(4):
            for name in names:
                here, step = getattr(rhythm, name), steps[name]
                for value in (here - step, here + step):
                    if name == "exposure" and not 0.02 <= value <= 1:
                        continue
                    # A longer exposure with the same middle changes the least else.
                    other = replace(rhythm, **{name: value}) if name != "exposure" else \
                        replace(rhythm, exposure=value, phase=rhythm.phase - rhythm.rate * (value - here) / 2)
                    if (now := left(other)) < best:
                        rhythm, best = other, now
            steps = {name: step * 0.6 for name, step in steps.items()}
        return rhythm


def small_size() -> int:
    return 240 * 17


def recipe(rhythm: Rhythm, number: int, numbers: np.ndarray, rows: int) -> tuple[np.ndarray, float]:
    """How to add up frames to get the film frame that frame ``number`` mostly shows.

    Returns the factors as [row, frame], and how much of other film frames frame ``number`` holds.
    """
    heights = (np.arange(rows) + 0.5) / rows - 0.5
    shares = rhythm.shares(numbers, heights)
    own = shares[:, list(numbers).index(number)]
    film = int(own.mean(0).argmax())
    inverse = np.linalg.inv(0.01 * np.eye(len(numbers)) + shares @ shares.transpose(0, 2, 1) + _SAME)
    factors = ((shares[..., film] + _SAME)[:, None] @ inverse)[:, 0]
    return factors / factors.sum(1, keepdims=True), float(1 - own[:, film].mean())
