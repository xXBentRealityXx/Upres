"""Color correction: an automatic pass for faded or tinted footage, plus manual controls.

Works on 16-bit frames before upscaling, so stretching contrast does not cause banding and
the network sees the corrected picture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import strips

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
_X = np.linspace(0, 1, 65536, dtype=np.float32)


@dataclass(frozen=True)
class Measurement:
    """What the automatic pass sees in one frame. All values are on a 0..1 scale."""
    shadow: np.ndarray                  # color of the darkest areas; faded blacks sit well above 0
    white: float
    middle: float
    cast: np.ndarray                    # per-channel gains that would neutralise the light
    chroma: float
    red_vividness: float                # of the strongest reds present, or 1 without any red
    layout: np.ndarray                  # tiny greyscale copy, for spotting cuts
    usable: bool                        # False for near-black or near-uniform frames


def _small(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, 256 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return frame.astype(np.float32) / (255.0 if frame.dtype == np.uint8 else 65535.0)


def _without_bars(image: np.ndarray, luma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop letterbox bars, which would otherwise pass for the scene's black level."""
    rows = np.flatnonzero(np.percentile(luma, 95, axis=1) > 0.06)
    cols = np.flatnonzero(np.percentile(luma, 95, axis=0) > 0.06)
    if rows.size < 8 or cols.size < 8:
        return image, luma
    # Bars have a soft edge after scaling, so step in by a pixel where one was found.
    area = tuple(slice(i[0] + (i[0] > 0), i[-1] + 1 - (i[-1] < n - 1)) for i, n in zip((rows, cols), luma.shape))
    return image[area], luma[area]


def layout(frame: np.ndarray) -> np.ndarray:
    """A tiny greyscale copy of an RGB or greyscale frame, for ``is_cut``."""
    small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small @ _LUMA if small.ndim == 3 else small) / (255.0 if frame.dtype == np.uint8 else 65535.0)


def measure(frame: np.ndarray) -> Measurement:
    arrangement = layout(frame)
    image = _small(frame)
    image, luma = _without_bars(image, image @ _LUMA)
    black, middle, white = (float(v) for v in np.percentile(luma, (0.5, 50, 99.5)))
    # Follow the color of the shadows too, since tape and film often fade towards a tint.
    dark = image[luma <= np.percentile(luma, 2)].mean(axis=0)
    shadow = np.clip(black + (dark - dark @ _LUMA), max(0.0, black - 0.06), black + 0.06)

    # Judge color with the grey veil removed, as it dilutes everything equally.
    clear = np.maximum(image - shadow, 0) / max(white - black, 0.1)
    high, low = clear.max(axis=2), clear.min(axis=2)
    chroma, vivid = float((high - low).mean()), (high - low) / np.maximum(high, 0.05)

    # Estimate the light's color from pixels that are neither clipped nor strongly colored.
    # A tint moves everything together, while a blue sky or green field is a colored object.
    fair = (high > 0.15) & (image.max(axis=2) < 0.97)
    cast = np.ones(3, np.float32)
    if fair.sum() > 0.05 * luma.size and chroma > 0.015:
        neutral = clear[fair][vivid[fair] <= np.percentile(vivid[fair], 40)]
        average = (neutral ** 4).mean(axis=0) ** 0.25
        cast = (average @ _LUMA) / np.maximum(average, 1e-3)

    red = _redness(*(clear[..., c].astype(np.float32) for c in range(3))) > 0.4
    red_vividness = float(np.percentile(vivid[red], 90)) if red.mean() > 0.002 else 1.0
    return Measurement(shadow, white, middle, cast, chroma, red_vividness, arrangement,
                       usable=white > 0.12 and white - black > 0.05)


def _redness(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """0..1 membership of the red hue range. Skin is orange enough to fall mostly outside."""
    low = cv2.min(green, blue)
    spread = cv2.max(cv2.subtract(red, low), 1e-6)
    hue = cv2.divide(cv2.subtract(green, blue), spread)        # 0 is red, 1 yellow, -1 magenta
    near = np.clip(1.5 - np.abs(hue + 0.02) * 3.6, 0, 1)
    colored = np.clip((cv2.divide(spread, cv2.max(red, 1e-6)) - 0.08) * 6, 0, 1)
    return near * colored * (red >= cv2.max(green, blue))


def automatic(m: Measurement) -> np.ndarray:
    """Correction for one frame, laid out like ``_IDENTITY``.

    Every value is limited, because a dim scene or a sunset may be exactly what was intended.
    """
    level = float(m.shadow @ _LUMA)
    wanted_black = float(np.clip(level - 0.02, 0, 0.2))
    black = m.shadow * (wanted_black / max(level, 1e-4))
    white = min(1.0, max(m.white, 0.68 if m.middle > 0.12 else 0.8) + 0.03)
    # Lift murky midtones part of the way to normal. Never push them down, and leave night
    # scenes, which have no bright areas to speak of, dark.
    stretched = np.clip((m.middle - wanted_black) / (white - wanted_black), 0.02, 0.98)
    gamma = float(np.clip((np.log(0.36) / np.log(stretched)) ** 0.5, 0.78, 1.0)) if m.white > 0.5 else 1.0
    # A small imbalance is more likely to be the subject than the light, so ease in from 3%.
    cast = np.clip(m.cast, 0.8, 1.25) - 1
    cast = 1 + cast * np.clip((np.abs(cast).max() - 0.03) / 0.05, 0, 1) * 0.9
    saturation = 0.0 if m.chroma < 0.015 else float(np.clip((0.16 - m.chroma) * 2.5, 0, 0.35))
    reds = float(np.clip((0.7 - m.red_vividness) * 1.2, 0, 0.5))
    return np.array([*black, white, gamma, *cast, saturation, reds, *m.shadow], np.float32)


# Black level per channel, white, gamma, gain per channel, saturation, reds, measured shadow.
_IDENTITY = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], np.float32)


def is_cut(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two layouts show different scenes. Fades and flashes keep the same structure."""
    lit = (a > 0.03) | (b > 0.03)      # black bars would make all scenes look alike
    if lit.mean() > 0.2:
        a, b = a[lit], b[lit]
    if np.abs(a - b).mean() < 0.04:
        return False
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum()) < 0.4 * float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6


class ColorGrade:
    """Stateful grader. Automatic values drift smoothly within a shot and reset at cuts."""

    def __init__(self, *, auto: float = 0, brightness: float = 0, contrast: float = 0, saturation: float = 0,
                 warmth: float = 0, blacks: float = 0, reds: float = 0, fps: float = 25,
                 card: Callable | None = None):
        """``card`` is an ``oncard.Color``."""
        self.auto, self.brightness, self.contrast = auto, brightness, contrast
        self.saturation, self.warmth = saturation, warmth
        self.blacks, self.reds, self._card = blacks, reds, card
        self.active = any((auto, brightness, contrast, saturation, warmth, blacks, reds))
        self._step = 1 - np.exp(-1 / max(1.0, 1.5 * fps))  # settles over about 1.5 seconds
        self._current: np.ndarray | None = None
        self._layout: np.ndarray | None = None
        self._lut: tuple[bytes, np.ndarray] | None = None

    @property
    def state(self) -> tuple:
        """What it remembers from earlier frames. Setting it carries on from there."""
        return self._current, self._layout

    @state.setter
    def state(self, value: tuple):
        self._current, self._layout = (None if v is None else np.asarray(v, np.float32) for v in value)

    def _follow(self, frame: np.ndarray) -> np.ndarray:
        m = measure(frame)
        cut = self._layout is not None and is_cut(self._layout, m.layout)
        self._layout = m.layout
        if not m.usable:  # hold through fades and black frames
            return _IDENTITY if self._current is None else self._current
        wanted = automatic(m)
        if self._current is None or cut:
            self._current = wanted
        else:
            self._current = self._current + (wanted - self._current) * self._step
        return self._current

    def _curves(self, values: np.ndarray) -> np.ndarray:
        key = values.tobytes()
        if self._lut and self._lut[0] == key:
            return self._lut[1]
        black, white, gamma, cast = values[0:3], float(values[3]), float(values[4]), values[5:8]
        warm = np.array([1 + 0.18 * self.warmth, 1.0, 1 - 0.18 * self.warmth])
        gains = cast * warm
        gains = gains / (gains @ _LUMA)  # change color without changing brightness
        out = np.empty((1, 65536, 3), np.uint16)
        for c in range(3):
            y = np.maximum((_X - black[c]) / (white - black[c]) * gains[c], 0) ** (gamma * 2.0 ** -self.brightness)
            if self.contrast:
                # An S-curve that pivots on mid grey and keeps black and white in place.
                s = np.clip(y, 0, 1)
                y = y + self.contrast * 0.9 * (s * s * (3 - 2 * s) - s)
            # Roll highlights off instead of clipping them.
            knee = 0.92
            over = np.maximum(y - knee, 0)
            peak = max(float(y[-1]) - knee, 0)
            if peak > 1 - knee:
                y = np.where(y > knee, knee + (1 - knee) * (1 - np.exp(-over / (1 - knee))), y)
            out[0, :, c] = np.round(np.clip(y, 0, 1) * 65535)
        self._lut = key, out
        return out

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame
        values = _IDENTITY
        if self.auto or self.blacks:
            measured = self._follow(frame)
            values = _IDENTITY + (measured - _IDENTITY) * self.auto
            # At full strength the darkest part of the picture becomes true black.
            values[0:3] = np.maximum(values[0:3], np.minimum(measured[10:13], 0.4) * self.blacks)
        extra, reds = float(values[8]), float(values[9]) + self.reds
        curves, colorful = self._curves(values), bool(self.saturation or extra > 0.01 or reds > 0.01)

        def here() -> np.ndarray:
            out = np.empty_like(frame)

            def work(top: int, bottom: int):
                part = cv2.LUT(frame[top:bottom], curves)
                out[top:bottom] = _saturate(part, self.saturation, extra, reds) if colorful else part

            strips.each(frame.shape, frame.itemsize, work)
            return out

        if self._card and colorful:     # the curves alone are quick
            return self._card(here, frame, curves, self.saturation, extra + max(self.saturation, 0) * 0.9, max(reds, 0))
        return here()


def _saturate(frame: np.ndarray, manual: float, extra: float, reds: float) -> np.ndarray:
    """Scale colorfulness. Boosts favour muted colors, so skin and vivid areas do not go neon."""
    image = frame.astype(np.float32)
    red, green, blue = cv2.split(image)
    luma = cv2.transform(image, _LUMA.reshape(1, 3))
    boost = extra + max(manual, 0) * 0.9
    factor = np.full(luma.shape, 1 + min(manual, 0), np.float32)
    if boost > 0:
        high = cv2.max(cv2.max(red, green), blue)
        low = cv2.min(cv2.min(red, green), blue)
        vivid = cv2.divide(cv2.subtract(high, low), cv2.max(high, 1.0))
        factor += boost * (1 - vivid)
    if reds > 0:
        factor *= 1 + 0.9 * reds * _redness(red, green, blue)
    keep = cv2.multiply(luma, 1 - factor)
    merged = cv2.merge([cv2.add(cv2.multiply(c, factor), keep) for c in (red, green, blue)])
    return cv2.add(merged, 0.0, dtype=cv2.CV_16U)
