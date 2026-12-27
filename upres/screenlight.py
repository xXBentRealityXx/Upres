"""Gives video filmed off a screen its blacks and colors back.

The darkest thing that a projector shows is not black, and the light of the room is added to that.
So a veil of light lies over the whole picture. The picture lights up the room too, and the room
the screen, so a part of the veil follows the brightness of each frame. Besides, cameras misjudge
what white is on a screen. None of these rules change during a recording. That is why they are
measured over all of it: some scene is dark at each place, bright scenes have dark spots, and the
colors of many scenes together are close to neutral.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .temporal import _peak

SIZE = 32, 18                   # of the copies that are measured
_GAMMA = 2.2
_LUMA = np.array([0.2126, 0.7152, 0.0722])
_RANGE, _LARGEST = 16.0, 2.0    # what the tables cover
_ROWS = 90                      # how much is corrected at once
_BLACK, _STEEPEST, _SOFT = 0.1, 2.0, 0.08   # how the darkest parts are treated
_NOISE = 3 / 255                # steps of this size in dark areas are the recording's, not the film's
_COLORLESS = 14 / 255           # below this, colors fade
_DARK = 16 / 255, 8 / 255       # where that smoothing ends, above the veil, and how gradually
_SHARES = np.arange(0, 0.0801, 0.004)       # of the average light, that may come back from the room
_FAR, _PRIOR = 0.01, 0.002                  # what counts as no black at all, and how much it takes to believe in a share
_ACROSS = 0.5                   # how much of the picture the light may vary over
_pool = ThreadPoolExecutor(8)


def _places(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1)


@dataclass(frozen=True)
class Light:
    """What is wrong with a recording."""
    veil: np.ndarray            # light that is always added, for red, green and blue
    spread: np.ndarray          # how that varies over the picture, as the factors of ``_places``
    gains: np.ndarray           # what makes white white, and bright
    gamma: float
    colorful: float
    share: float = 0.0          # how much of the average light of a frame is added to it as well

    def of(self, average: np.ndarray) -> np.ndarray:
        """The whole veil of a frame, whose average light is ``average``."""
        return self.veil + self.share * average

    def save(self) -> np.ndarray:
        return np.concatenate([self.veil, self.spread, self.gains, [self.gamma, self.colorful, self.share]])

    @classmethod
    def load(cls, values: np.ndarray) -> "Light":
        return cls(values[:3], values[3:9], values[9:12], *map(float, values[12:]))


def measure(samples: list[np.ndarray]) -> Light | None:
    """Study RGB pictures from all over a recording, that show only the screen."""
    if not samples:
        return None
    small = np.stack([cv2.resize(cv2.multiply(s, 1.0, scale=1.0 / _peak(s), dtype=cv2.CV_32F), SIZE, interpolation=cv2.INTER_AREA) for s in samples])
    light = small.astype(np.float64) ** _GAMMA
    count = len(light)
    luma = light @ _LUMA
    if np.percentile(luma, 99) < 0.01:
        return None

    # The veil at each place is what the darkest moment there shows, unless nothing dark ever was there.
    places, lowest = _places(*SIZE).reshape(-1, 6), np.percentile(luma, 3, axis=0).ravel()
    spread = np.eye(6)[0]
    for _ in range(3):
        # The darkest spots, not counting that some places get less light than others.
        even = light / _shape(spread, *SIZE)[..., None]
        darkest = np.argsort((even @ _LUMA).reshape(count, -1), axis=1)[:, :max(2, places.shape[0] // 100)]
        low = np.take_along_axis(even.reshape(count, -1, 3), darkest[..., None], axis=1).mean(axis=1)
        veil = np.percentile(low, 10, axis=0)
        weight, level = np.ones(len(lowest)), float(veil @ _LUMA) + 1e-4
        for _ in range(40):
            fit = np.linalg.solve(places.T @ (weight[:, None] * places) + np.diag([0, 0.5, 0.5, 2, 2, 2]), places.T @ (weight * lowest))
            above = lowest - places @ fit
            weight = np.where(above > 0, 0.03 / (1 + (above / (0.3 * level)) ** 2), 1.0)
        average = float((places @ fit).mean())
        if average < 1e-6:
            break
        spread = fit / average

    average = light.mean(axis=(1, 2))
    share, veil = _follows(low, average, veil)
    clear = np.maximum(light - (veil + share * average)[:, None, None] * _shape(spread, *SIZE)[..., None], 0)
    # Every picture counts the same, and what is hardly colored counts the most.
    bright = np.percentile((clear @ _LUMA).reshape(count, -1), 98, axis=1)[:, None, None, None]
    even, gains = clear / (bright + 1e-4), np.ones(3)
    for _ in range(8):
        now = even * gains
        high, short = now.max(axis=-1), now.min(axis=-1)
        weight = ((high > 0.12) & (high < 1.3)) * np.exp(-(((high - short) / (high + 1e-3)) / 0.3) ** 2)
        weight /= weight.sum(axis=(1, 2), keepdims=True) + 20
        mean = (now * weight[..., None]).sum(axis=(0, 1, 2))
        if mean.min() > 1e-6:
            gains = gains * (mean @ _LUMA) / mean
    gains = np.clip(gains, 0.55, 1.8) ** 0.9
    clear = clear * gains
    # The brightest scenes tell what white is. Dark films have few of those.
    white = np.percentile(np.percentile((clear @ _LUMA).reshape(count, -1), 99.5, axis=1), 92)
    gain = float(np.clip(1 / max(white, 1e-3), 0.8, 3))
    shown = np.clip(clear * gain, 0, 1) ** (1 / _GAMMA)
    middle = float(np.clip(np.median((shown @ _LUMA).mean(axis=(1, 2))), 0.05, 0.95))
    gamma = float(np.clip((np.log(0.42) / np.log(middle)) ** 0.3, 1.0, 1.05))
    shown = shown ** gamma
    colorful = 1 + float(np.clip((0.15 - (shown.max(axis=-1) - shown.min(axis=-1)).mean()) * 1.5, 0, 0.3))
    return Light(veil, spread, gains * gain, gamma, colorful, share)


def _follows(low: np.ndarray, average: np.ndarray, veil: np.ndarray) -> tuple[float, np.ndarray]:
    """How much the veil grows with the light of the picture, and what is left without any.

    ``low`` is the darkest light in each picture. The veil is never above that, and in most pictures not far below.
    """
    if len(low) < 12:
        return 0.0, veil
    dark, bright = low @ _LUMA, average @ _LUMA
    order = np.argsort(bright)
    # Few films are bright for long, so stretches of brightness count, and not pictures.
    weight = np.empty(len(low))
    weight[order] = np.gradient(bright[order])
    weight = np.clip(weight, 0, 3 * weight.mean()) + 0.3 * weight.mean()
    weight /= weight.sum()
    best = (np.inf, 0.0)
    for share in _SHARES:
        rest = dark - share * bright
        base = np.sort(rest)
        for level in base[:len(base) // 3]:
            gap = rest - max(level, 0)
            # Hardly any picture may be darker than its veil, and black is common in pictures but not in all of them.
            left = float((weight * np.where(gap < 0, -8 * gap, np.minimum(gap, _FAR))).sum()) + _PRIOR * share
            best = min(best, (left, share))
    share = best[1]
    return share, np.maximum(np.percentile(low - share * average, 10, axis=0), 0)


def _shape(spread: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.clip(_places(width, height) @ spread, 1 - _ACROSS, 1 + 1.6 * _ACROSS)


class _Smoother:
    """Smooths what differs by little more than ``noise``, and keeps real edges."""

    def __init__(self, frame: np.ndarray, noise: float):
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (max(16, width // 4), max(9, height // 4)), interpolation=cv2.INTER_AREA)
        small = cv2.multiply(small, 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_32F)
        size = (max(3, small.shape[1] // 24 * 2 + 1),) * 2
        mean = cv2.blur(small, size)
        variance = cv2.max(cv2.subtract(cv2.blur(cv2.multiply(small, small), size), cv2.multiply(mean, mean)), 0)
        slope = cv2.divide(variance, cv2.add(variance, (noise * noise,) * 4))
        self._factors = cv2.blur(slope, size), cv2.blur(cv2.subtract(mean, cv2.multiply(slope, mean)), size)
        self._across, self._down = small.shape[1] / width, small.shape[0] / height

    def __call__(self, part: np.ndarray, top: int) -> np.ndarray:
        """Smooth the rows of the frame that begin at ``top``."""
        place = np.array([[self._across, 0, self._across / 2 - 0.5], [0, self._down, (top + 0.5) * self._down - 0.5]])
        slope, base = (cv2.warpAffine(f, place, part.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE) for f in self._factors)
        return cv2.add(cv2.multiply(slope, part), base)


def _curve(levels: np.ndarray) -> np.ndarray:
    """How bright something is without the veil. Both are given as multiples of the veil's own level.

    Next to black, the true curve is infinitely steep. Recordings are coarse there, so it would tear
    one step of brightness into black on one side and grey on the other. A line replaces that part.
    """
    true = np.maximum(levels ** _GAMMA - 1, 0) ** (1 / _GAMMA)
    line = _BLACK + _STEEPEST * (levels - 1)
    line = _SOFT * np.logaddexp(0, line / _SOFT)
    return np.where(levels > 1.25, -0.05 * np.logaddexp(-true / 0.05, -line / 0.05), line)


class Restorer:
    """Corrects frames. ``strength`` goes from 0 to 1, and ``more`` from -1 for leaving the veil to 1 for taking twice as much away."""

    def __init__(self, light: Light | None, strength: float, more: float = 0.0):
        self.active = light is not None and strength > 0
        if not self.active:
            return
        self._light, self._strength = light, strength
        self._places, self._share = None, strength * (1 + more)
        levels = np.linspace(0, _RANGE, 65536)
        self._taken = np.clip(levels - _curve(levels), 0, 2).astype(np.float32).reshape(1, -1)
        codes = np.linspace(0, 1, 65536) * _LARGEST
        knee = 0.9
        codes = np.where(codes > knee, knee + (1 - knee) * (1 - np.exp(-np.maximum(codes - knee, 0) / (1 - knee))), codes)
        self._table = np.round(np.clip(codes, 0, 1) ** (light.gamma ** strength) * 65535).astype(np.uint16).reshape(1, -1)
        color = 1 + (light.colorful - 1) * strength
        self._mix = (color * np.eye(3) + (1 - color) * np.repeat(_LUMA[None], 3, axis=0)).astype(np.float32)

    def _prepare(self, width: int, height: int):
        shape = cv2.resize(_shape(self._light.spread, 64, 36).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
        self._places = cv2.merge([cv2.pow(shape, 1 / _GAMMA)] * 3)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """16-bit RGB, from any RGB frame."""
        if not self.active:
            return frame
        height, width = frame.shape[:2]
        if self._places is None or self._places.shape[:2] != (height, width):
            self._prepare(width, height)
        small = cv2.multiply(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_64F)
        levels = (self._light.of((small ** _GAMMA).mean(axis=(0, 1))) * self._share) ** (1 / _GAMMA)
        smoother, out = _Smoother(frame, _NOISE), np.empty((height, width, 3), np.uint16)

        def restore(top: int):
            rows = slice(top, top + _ROWS)
            out[rows] = self._restore(frame[rows], cv2.max(cv2.multiply(self._places[rows], (*levels, 0)), (0.5 / 255,) * 4), smoother, top)

        list(_pool.map(restore, range(0, height, _ROWS)))   # strips fit in the processor's cache
        return out

    def _restore(self, frame: np.ndarray, veil: np.ndarray, smoother: _Smoother, top: int) -> np.ndarray:
        seen = cv2.multiply(frame, 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_32F)
        # Recordings have flat patches in dark areas. They turn into slopes before they are made clearer.
        dark = cv2.multiply(cv2.subtract(cv2.add(veil, (sum(_DARK),) * 4), seen), (1 / _DARK[0],) * 4)
        dark = cv2.min(cv2.max(dark, 0), (1,) * 4)
        seen = cv2.add(seen, cv2.multiply(cv2.subtract(smoother(seen, top), seen), dark, scale=self._strength))
        levels = cv2.divide(seen, veil, scale=65535 / _RANGE, dtype=cv2.CV_16U)
        clear = cv2.subtract(seen, cv2.multiply(cv2.LUT(levels, self._taken), veil))
        gains = self._light.gains ** (self._strength / _GAMMA)
        codes = cv2.multiply(clear, (*(float(g) * 65535 / _LARGEST for g in gains), 0), dtype=cv2.CV_16U)
        result = cv2.transform(cv2.LUT(codes, self._table), self._mix).astype(np.float32)
        # Next to black, all color is an accident of the compression.
        grey = cv2.transform(result, _LUMA[None].astype(np.float32))
        color = cv2.min(cv2.multiply(grey, 1 / (65535 * _COLORLESS)), 1)
        color = 1 - (1 - color) * self._strength
        return cv2.blendLinear(result, cv2.merge([grey] * 3), color, 1 - color).astype(np.uint16)


class Edges:
    """Makes the edges of the picture brighter, or darker. The corners change by ``amount`` stops, from -1 to 1."""

    def __init__(self, amount: float):
        self._amount, self._gain = amount, None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if not self._amount:
            return frame
        height, width = frame.shape[:2]
        if self._gain is None or self._gain.shape[:2] != (height, width):
            y, x = np.mgrid[-1:1:36j, -1:1:64j]
            gain = 2 ** (self._amount * (x * x + y * y) / 2 / _GAMMA)
            self._gain = cv2.merge([cv2.resize(gain.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)] * 3)
        out = np.empty((height, width, 3), np.uint16)

        def change(top: int):
            rows = slice(top, top + _ROWS)
            out[rows] = cv2.multiply(frame[rows], self._gain[rows], scale=65535 / _peak(frame), dtype=cv2.CV_16U)

        list(_pool.map(change, range(0, height, _ROWS)))
        return out
