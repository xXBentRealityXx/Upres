"""Matches the colors of a video to a good picture of the same moment.

No program can know which colors a film is meant to have. A picture of one moment, such as a frame
of the trailer, shows it. The picture is laid over the same frame of the video, and the two are
compared place by place. What turns one into the other is then used for the whole video: a mix of
the three colors in linear light, which undoes tints and how cameras see a screen, a bend for each,
since tints are often stronger in the shadows, one curve for all three, which undoes how contrast was
changed, and small corrections of each hue for what is left.
Lenses and projectors also make the edges darker than the middle. That is evened out first.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .temporal import _peak

_GAMMA = 2.2
_LUMA = np.array([0.2126, 0.7152, 0.0722])
_KNOTS = np.array([0, 0.04, 0.1, 0.18, 0.28, 0.4, 0.55, 0.7, 0.85, 1.05, 1.4])
_ACROSS = 128            # places that are compared, side by side
_MIXING = 0.02           # how much it takes to mix colors, instead of only changing their strength
_BENDING = 0.002         # how much it takes to bend one color
_HOLD = 6e-4             # how much it takes to change a hue
_FEW = 0.003             # kinds of colors that cover less than this say less
_LARGEST = 6.0           # the brightest light that the tables cover
_ROWS = 90               # how much is corrected at once
LARGEST_FILE, LARGEST_VIDEO = 100 << 20, 8 << 30
ALIKE = 0.75             # see likeness
FEWEST = 25              # details in common that prove that both show the same
_pool = ThreadPoolExecutor(8)


class MatchError(ValueError):
    pass


def read(path: str) -> np.ndarray:
    """A picture as RGB."""
    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    picture = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
    if picture is None:
        raise MatchError("This picture could not be read. Use a PNG, JPEG or WebP file.")
    if min(picture.shape[:2]) < 100 or max(picture.shape[:2]) > 16 * min(picture.shape[:2]):
        raise MatchError("This picture is too small to compare.")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def likeness(seen: np.ndarray, good: np.ndarray) -> float:
    """1 if what is brighter in one is brighter in the other, near 0 if they do not show the same."""
    ranks = [np.argsort(np.argsort(colors @ _LUMA)) for colors in (seen, good)]
    return float(np.corrcoef(*ranks)[0, 1])


def _hat(values: np.ndarray) -> np.ndarray:
    """How much each knot of the curve counts for each value."""
    values = np.clip(values, 0, _KNOTS[-1] - 1e-6)
    below = np.clip(np.searchsorted(_KNOTS, values, "right") - 1, 0, len(_KNOTS) - 2)
    part = (values - _KNOTS[below]) / (_KNOTS[below + 1] - _KNOTS[below])
    out = np.zeros((*values.shape, len(_KNOTS)))
    np.put_along_axis(out, below[..., None], (1 - part)[..., None], -1)
    np.put_along_axis(out, below[..., None] + 1, part[..., None], -1)
    return out


def _spots(places: np.ndarray) -> np.ndarray:
    """What the evenness of the light is made of. ``places`` holds x and y from -1 to 1."""
    x, y = places[..., 0], places[..., 1]
    return np.stack([x, y, x * x, y * y], axis=-1)


def _hues(codes: np.ndarray) -> np.ndarray:
    """How much pure red, green, blue, yellow, cyan and magenta there is in each color. Greys have none."""
    red, green, blue = np.moveaxis(codes, -1, 0)
    parts = [red - np.maximum(green, blue), green - np.maximum(red, blue), blue - np.maximum(red, green),
             np.minimum(red, green) - blue, np.minimum(green, blue) - red, np.minimum(red, blue) - green]
    return np.maximum(np.stack(parts, axis=-1), 0)


@dataclass(frozen=True)
class Match:
    mix: np.ndarray              # 3 x 3, in linear light
    curve: np.ndarray            # what the knots become
    hues: np.ndarray             # 6 x 3, what each hue adds to red, green and blue
    bends: np.ndarray            # an exponent for red, green and blue
    shade: np.ndarray            # how the brightness changes over the picture, in stops, for ``_spots``

    def __str__(self) -> str:
        return ",".join(f"{v:.4f}" for v in [*self.mix.ravel(), *self.curve, *self.hues.ravel(), *self.bends, *self.shade])

    @classmethod
    def parse(cls, text: str) -> "Match":
        values = text.split(",")
        if len(values) != 34 + len(_KNOTS) or not all(re.fullmatch(r"-?\d{1,2}(\.\d{1,6})?", v) for v in values):
            raise MatchError("match must be the text that Upres made from a good picture")
        numbers = np.array([float(v) for v in values])
        curve, hues, bends, shade = numbers[9:-25], numbers[-25:-7], numbers[-7:-4], numbers[-4:]
        if (np.abs(numbers[:9]).max() > 8 or np.abs(hues).max() > 2 or np.abs(shade).max() > 3 or bends.min() < 0.3 or bends.max() > 3
                or curve.min() < 0 or curve.max() > 2 or np.diff(curve).min() < 0):
            raise MatchError("match is out of range")
        return cls(numbers[:9].reshape(3, 3), curve, hues.reshape(6, 3), bends, shade)

    def codes(self, codes: np.ndarray, places: np.ndarray) -> np.ndarray:
        """Exact, for few values."""
        light = codes ** _GAMMA * 2 ** (_spots(places) @ self.shade)[..., None]
        light = np.maximum(light @ self.mix.T, 0) ** (self.bends / _GAMMA)
        base = np.clip(np.interp(light, _KNOTS, self.curve), 0, 1)
        return np.clip(base + _hues(base) @ self.hues, 0, 1)


def fit(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Match:
    """What turns colors of the video into those of good pictures, given as lists of RGB from 0 to 1, and where they are."""
    seen, good, places = (np.concatenate([np.asarray(p[i], np.float64) for p in pairs]) for i in (0, 1, 2))
    plain = light = np.maximum(seen, 0) ** _GAMMA
    spots, shade = _spots(places), np.zeros(4)
    # Rare colors say as much as those that fill the picture.
    cells = np.clip((good * 7).astype(int), 0, 6) @ (49, 7, 1)
    common = 1 / (np.bincount(cells, minlength=343)[cells] + 0.003 * len(cells)) ** 0.7
    common /= common.mean()
    mix, curve, bends, trust = np.eye(3), _KNOTS.copy(), np.ones(3), np.ones(len(seen))
    bend = np.diff(np.eye(len(_KNOTS)), 2, axis=0)
    importance = np.array([1.0, 1.4, 0.7])
    for turn in range(40):
        # The mix, for the curve so far. What is all white in the good picture does not tell.
        wanted = np.interp(good, curve, _KNOTS) ** (1 / bends)
        slope = 1 / (_GAMMA * np.maximum(wanted, 0.05) ** (_GAMMA - 1))        # errors count as the eye sees them
        for c in range(3):
            w = common * trust * (good[:, c] < 0.97) * slope[:, c] ** 2
            w = w / (w.sum() + 1e-9)
            target, middle = wanted[:, c] ** _GAMMA, float((w * light[:, c] ** 2).sum()) + 1e-9
            aim = np.zeros(3)
            aim[c] = float((w * light[:, c] * target).sum()) / middle           # rather a gain than a mix
            hold = np.diag(np.where(np.arange(3) == c, 0.002, _MIXING)) * middle
            mix[c] = np.linalg.solve((light * w[:, None]).T @ light + hold, (light * w[:, None]).T @ target + hold @ aim)
        mix = mix / max(float(_LUMA @ mix @ np.ones(3)), 1e-3)                  # brightness is for the curve
        # The curve, for that mix.
        before = np.maximum(light @ mix.T, 1e-9) ** (1 / _GAMMA)
        if turn > 2:
            codes, aim = before ** bends, np.interp(good, curve, _KNOTS)
            slope = np.log(before) * codes
            w = (common * trust)[:, None] * (good < 0.97) * (good > 0.01)
            hold = _BENDING * w.sum(axis=0) + 1e-9
            step = ((w * slope * (aim - codes)).sum(axis=0) - hold * (bends - 1)) / ((w * slope ** 2).sum(axis=0) + hold)
            bends = np.clip(bends + 0.5 * step, 0.6, 1.7)
            bends = bends / float(np.exp(_LUMA @ np.log(bends)))                # what they share is for the curve
        codes = before ** bends
        weight = (common * trust)[:, None] * importance * ((good < 0.985) | (np.interp(codes, _KNOTS, curve) < 0.985))
        rows, w = _hat(codes).reshape(-1, len(_KNOTS)), weight.ravel()
        total = w.sum() + 1e-9
        curve = np.linalg.solve((rows * w[:, None]).T @ rows / total + 0.004 * bend.T @ bend + 1e-4 * np.eye(len(_KNOTS)),
                                (rows * w[:, None]).T @ good.ravel() / total + 0.004 * bend.T @ (bend @ _KNOTS) + 1e-4 * _KNOTS)
        curve[0] = np.clip(curve[0], 0, 0.02)
        curve = np.maximum.accumulate(np.clip(curve, 0, 2) + 1e-4 * np.arange(len(curve)))
        if turn > 5:      # leave out what is not the same in both, once most of it fits
            gap = np.abs(np.clip(np.interp(codes, _KNOTS, curve), 0, 1) - good).mean(axis=1)
            trust = 1 / (1 + (gap / 0.05) ** 2)
            # How much brighter the good picture is at each place, where neither is black or white.
            now, aim = np.maximum(codes, 1e-3) ** _GAMMA @ _LUMA, np.interp(good, curve, _KNOTS) ** _GAMMA @ _LUMA
            w = trust * ((now > 0.004) & (aim > 0.004) & (good.max(axis=1) < 0.97))
            if w.sum() > 100:
                more = np.clip(np.log2(np.maximum(aim, 1e-4) / now), -1.5, 1.5)
                rows = np.column_stack([spots, np.ones(len(spots))])
                left = (rows * w[:, None]).T @ rows / w.sum() + np.diag([0.02] * 4 + [0])
                shade = np.clip(shade + 0.5 * (np.linalg.solve(left, (rows * w[:, None]).T @ (more + spots @ shade) / w.sum())[:4] - shade), -1.2, 1.2)
                light = plain * 2 ** (spots @ shade)[:, None]
    mix, curve = np.clip(mix, -8, 8), np.clip(curve, 0, 2)
    base = Match(mix, curve, np.zeros((6, 3)), bends, shade).codes(np.maximum(seen, 0), places)
    hues, amounts, trust = np.zeros((6, 3)), _hues(base), np.ones(len(seen))
    # Here, a narrow red cape says as much as all the skin next to it.
    strongest = np.argmax(np.concatenate([np.full((len(base), 1), 0.02), amounts], axis=1), axis=1)
    purity = np.clip((amounts.max(axis=1) / np.maximum(base.max(axis=1), 0.05) * 8).astype(int), 0, 7)
    kinds = strongest * 32 + purity * 4 + np.clip((base.max(axis=1) * 4).astype(int), 0, 3)
    alone = 1 / (np.bincount(kinds)[kinds] + _FEW * len(kinds))
    for _ in range(8):
        w = alone * trust
        w = w / w.sum()
        # What the picture hardly shows stays as it is.
        hues = np.linalg.solve((amounts * w[:, None]).T @ amounts + _HOLD * np.eye(6), (amounts * w[:, None]).T @ (good - base))
        trust = 1 / (1 + (np.abs(np.clip(base + amounts @ hues, 0, 1) - good).mean(axis=1) / 0.08) ** 2)
    return Match(mix, curve, np.clip(hues, -1, 1), bends, shade)


def agreeing(scenes: list[tuple]) -> list[tuple]:
    """Leaves out scenes whose colors do not follow the same rules as the rest, such as those that a trailer shows in other colors."""
    scenes = list(scenes)
    while len(scenes) > 3:
        found = fit([tuple(part[::max(1, len(s[0]) // 2000)] for part in s) for s in scenes])
        gaps = np.array([np.abs(np.clip(found.codes(s, where), 0, 1) - g).mean() for s, g, where in scenes])
        worst = int(gaps.argmax())
        if gaps[worst] < max(0.02, 2 * float(np.median(gaps))):
            break
        del scenes[worst]
    return scenes


def _grey(frame: np.ndarray, width: int) -> np.ndarray:
    small = cv2.resize(frame, (width, round(width * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
    if small.dtype != np.uint8:
        small = np.uint8(small >> 8)
    return cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))


class Finder:
    """Finds a good picture in frames of the video."""

    def __init__(self, picture: np.ndarray, width: int = 1280):
        self.picture, self.width = picture, width
        self._grey = _grey(picture, self.width)
        self._points, self._looks = self._details(self._grey)

    @staticmethod
    def _details(grey: np.ndarray):
        return cv2.SIFT_create(4000, contrastThreshold=0.01).detectAndCompute(grey, None)

    def place(self, frame: np.ndarray) -> tuple[int, np.ndarray | None]:
        """How many details fit, and what moves the good picture onto the frame. Both are ``width`` wide."""
        points, looks = self._details(_grey(frame, self.width))
        if looks is None or self._looks is None or min(len(points), len(self._points)) < FEWEST:
            return 0, None
        pairs = cv2.BFMatcher().knnMatch(self._looks, looks, k=2)
        pairs = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < 0.75 * b.distance]
        if len(pairs) < FEWEST:
            return len(pairs), None
        good = np.float32([self._points[p.queryIdx].pt for p in pairs])
        seen = np.float32([points[p.trainIdx].pt for p in pairs])
        cv2.setRNGSeed(1)
        matrix, fits = cv2.findHomography(good, seen, cv2.USAC_MAGSAC, 5.0)
        if matrix is None:
            return 0, None
        corners = cv2.perspectiveTransform(np.float32([[[0, 0], [1, 0], [1, 1], [0, 1]]]) * self._grey.shape[1::-1], matrix)[0]
        size = cv2.contourArea(corners.astype(np.float32)) / self._grey.size
        if not (0.15 < size < 7 and cv2.isContourConvex(corners.astype(np.float32))):
            return 0, None                                              # chance, not the same picture
        return int(fits.sum()), matrix

    def pairs(self, frame: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The colors of the frame and of the good picture at the same places, and the places."""
        width = self.width
        height = round(width * frame.shape[0] / frame.shape[1])
        seen, good = (cv2.resize(f, (width, round(width * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA) for f in (frame, self.picture))
        moved = cv2.warpPerspective(good, matrix, (width, height), flags=cv2.INTER_LINEAR)
        there = cv2.warpPerspective(np.full(good.shape[:2], 255, np.uint8), matrix, (width, height))
        # Lenses bend, and things move between two frames. Follow what the straight fit leaves.
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow.setFinestScale(2)
        shift = cv2.GaussianBlur(flow.calc(_grey(seen, width), _grey(moved, width), None), (0, 0), 6)
        y, x = np.mgrid[:height, :width].astype(np.float32)
        x, y = x + shift[..., 0], y + shift[..., 1]
        moved, there = cv2.remap(moved, x, y, cv2.INTER_LINEAR), cv2.remap(there, x, y, cv2.INTER_NEAREST)
        size = _ACROSS, round(_ACROSS * height / width)
        inside = cv2.resize(cv2.erode(np.uint8(there > 250), np.ones((15, 15)), borderValue=0).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.99
        calm = lambda f: cv2.resize(cv2.GaussianBlur(cv2.multiply(f, 1.0, scale=1 / _peak(f), dtype=cv2.CV_32F), (0, 0), 3), size, interpolation=cv2.INTER_AREA)  # noqa: E731
        y, x = np.mgrid[-1:1:size[1] * 1j, -1:1:size[0] * 1j]
        return calm(seen)[inside], calm(moved)[inside], np.stack([x, y], axis=-1)[inside]


class Matcher:
    """Corrects frames."""

    def __init__(self, text: str, strength: float = 1.0):
        self.active, self._strength = bool(text) and strength > 0, strength
        if not self.active:
            return
        self._match = match = Match.parse(text)
        self._light = (np.linspace(0, 1, 65536) ** _GAMMA).astype(np.float32).reshape(1, -1)
        self._mix = match.mix.astype(np.float32)
        light = np.linspace(0, 1, 65536) ** 2 * _LARGEST        # finer in the dark
        self._codes = [np.clip(np.interp(light ** (bend / _GAMMA), _KNOTS, match.curve), 0, 1).astype(np.float32).reshape(1, -1)
                       for bend in match.bends]
        self._shade: np.ndarray | None = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """16-bit RGB, from any RGB frame."""
        if not self.active:
            return frame
        height, width = frame.shape[:2]
        if self._shade is None or self._shade.shape != (height, width):
            y, x = np.mgrid[-1:1:36j, -1:1:64j]
            stops = _spots(np.stack([x, y], axis=-1)) @ self._match.shade
            self._shade = cv2.resize((2 ** stops).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
        out = np.empty((height, width, 3), np.uint16)

        def correct(top: int):
            rows = slice(top, top + _ROWS)
            out[rows] = self._correct(frame[rows], self._shade[rows])

        list(_pool.map(correct, range(0, height, _ROWS)))
        return out

    def _correct(self, frame: np.ndarray, shade: np.ndarray) -> np.ndarray:
        if frame.dtype == np.uint8:
            frame = frame.astype(np.uint16) * 257
        seen, light = frame, cv2.transform(cv2.LUT(frame, self._light), self._mix)
        light = cv2.sqrt(cv2.max(cv2.multiply(light, cv2.merge([shade] * 3)), 0))
        levels = cv2.split(cv2.multiply(light, 1.0, scale=65535 / _LARGEST ** 0.5, dtype=cv2.CV_16U))
        red, green, blue = (cv2.LUT(level, table) for level, table in zip(levels, self._codes))
        base = cv2.merge([red, green, blue])
        parts = [cv2.subtract(red, cv2.max(green, blue)), cv2.subtract(green, cv2.max(red, blue)), cv2.subtract(blue, cv2.max(red, green)),
                 cv2.subtract(cv2.min(red, green), blue), cv2.subtract(cv2.min(green, blue), red), cv2.subtract(cv2.min(red, blue), green)]
        hues = self._match.hues.astype(np.float32)
        added = cv2.add(cv2.transform(cv2.max(cv2.merge(parts[:3]), 0), hues[:3].T), cv2.transform(cv2.max(cv2.merge(parts[3:]), 0), hues[3:].T))
        out = cv2.multiply(cv2.add(base, added), 1.0, scale=65535, dtype=cv2.CV_16U)
        return out if self._strength >= 1 else cv2.addWeighted(out, self._strength, seen, 1 - self._strength, 0)
