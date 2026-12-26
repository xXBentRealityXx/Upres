"""Gives video filmed off a screen its blacks and colors back.

The darkest thing that a projector shows is not black, and the light of the room is added to that.
So a veil of light lies over the whole picture. Besides, cameras misjudge what white is on a
screen. Both hardly change during a recording. That is why they are measured over all of it: some
scene is dark at each place, and the colors of many scenes together are close to neutral.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .temporal import _peak

SIZE = 32, 18                   # of the copies that are measured
_GAMMA = 2.2
_LUMA = np.array([0.2126, 0.7152, 0.0722])
_OFFSET, _LARGEST = 0.01, 4.0   # what the tables cover
_ACROSS = 0.5                   # how much of the picture the light may vary over


def _places(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1)


@dataclass(frozen=True)
class Light:
    """What is wrong with a recording."""
    veil: np.ndarray            # light that was added, for red, green and blue
    spread: np.ndarray          # how that varies over the picture, as the factors of ``_places``
    gains: np.ndarray           # what makes white white, and bright
    gamma: float
    colorful: float

    def save(self) -> np.ndarray:
        return np.concatenate([self.veil, self.spread, self.gains, [self.gamma, self.colorful]])

    @classmethod
    def load(cls, values: np.ndarray) -> "Light":
        return cls(values[:3], values[3:9], values[9:12], float(values[12]), float(values[13]))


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

    clear = np.maximum(light - veil * _shape(spread, *SIZE)[..., None], 0)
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
    white = np.percentile(np.percentile((clear @ _LUMA).reshape(count, -1), 99.5, axis=1), 75)
    gain = float(np.clip(1 / max(white, 1e-3), 0.8, 3))
    shown = np.clip(clear * gain, 0, 1) ** (1 / _GAMMA)
    middle = float(np.clip(np.median((shown @ _LUMA).mean(axis=(1, 2))), 0.05, 0.95))
    gamma = float(np.clip((np.log(0.42) / np.log(middle)) ** 0.3, 0.8, 1.05))
    shown = shown ** gamma
    colorful = 1 + float(np.clip((0.15 - (shown.max(axis=-1) - shown.min(axis=-1)).mean()) * 1.5, 0, 0.3))
    return Light(veil, spread, gains * gain, gamma, colorful)


def _shape(spread: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.clip(_places(width, height) @ spread, 1 - _ACROSS, 1 + 1.6 * _ACROSS)


class Restorer:
    """Corrects frames. ``strength`` goes from 0 to 1."""

    def __init__(self, light: Light | None, strength: float):
        self.active = light is not None and strength > 0
        if not self.active:
            return
        self._light, self._strength = light, strength
        self._veil: np.ndarray | None = None
        toe = 0.15 * float(light.veil.mean()) * strength + 1e-6
        codes = np.linspace(0, 1, 65536) ** 2 * (_LARGEST + _OFFSET) - _OFFSET
        codes = toe * (np.logaddexp(0, codes / toe) - np.log(2))           # into black gently, because dark parts are noisy
        knee = 0.8
        codes = np.where(codes > knee, knee + (1 - knee) * (1 - np.exp(-np.maximum(codes - knee, 0) / (1 - knee))), codes)
        codes = np.clip(codes, 0, 1) ** (light.gamma ** strength / _GAMMA)
        self._table = np.round(codes * 65535).astype(np.uint16).reshape(1, -1)
        color = 1 + (light.colorful - 1) * strength
        self._mix = (color * np.eye(3) + (1 - color) * np.repeat(_LUMA[None], 3, axis=0)).astype(np.float32)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """16-bit RGB, from any RGB frame."""
        if not self.active:
            return frame
        light, strength = self._light, self._strength
        height, width = frame.shape[:2]
        if self._veil is None or self._veil.shape[:2] != (height, width):
            small = _shape(light.spread, 64, 36).astype(np.float32)
            shape = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
            self._veil = cv2.merge([shape * float(v * strength * 0.97) for v in light.veil])
        clear = cv2.subtract(cv2.pow(cv2.multiply(frame, 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_32F), _GAMMA), self._veil)
        gains = light.gains ** strength
        # The table is finer in the dark.
        codes = cv2.multiply(clear, (*(float(g) for g in gains), 0))
        codes = cv2.sqrt(cv2.max(cv2.add(codes, (_OFFSET,) * 4), 0))
        codes = cv2.multiply(codes, 1.0, scale=65535 / np.sqrt(_LARGEST + _OFFSET), dtype=cv2.CV_16U)
        return cv2.transform(cv2.LUT(codes, self._table), self._mix)
