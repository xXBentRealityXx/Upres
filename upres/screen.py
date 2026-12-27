"""Repairs video filmed off a projector screen or TV.

Finds the screen, flattens it to a rectangle, follows it when the camera moves, and evens out
the flicker and rolling bands that appear when a camera and a projector are out of step.
"""

from __future__ import annotations

import collections
import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable

import cv2
import numpy as np

from . import ffmpeg, screenlight
from .color import is_cut, layout
from .temporal import _to_integer

WIDTH = 960                     # size at which the screen is followed
SHAPES = {"4:3": 4 / 3, "16:9": 16 / 9, "1.85:1": 1.85, "2:1": 2.0, "2.39:1": 2.39}
_LENS = 0.8                     # focal length of a typical phone, relative to the picture's long side


# --- Corners ---------------------------------------------------------------------

@dataclass(frozen=True)
class Marks:
    """Where the screen is: corners clockwise from the top left, as fractions of the picture."""
    corners: np.ndarray
    time: float = 0.0           # when it was there

    @classmethod
    def parse(cls, text: str) -> "Marks":
        """From ``x,y,x,y,x,y,x,y`` and optionally a time in seconds."""
        try:
            values = [float(v) for v in text.split(",")]
        except ValueError:
            values = []
        if len(values) not in (8, 9) or not np.isfinite(values).all():
            raise ValueError("corners must be 8 numbers, for four corners clockwise from the top left")
        corners, time = np.array(values[:8]).reshape(4, 2), max(0.0, values[8]) if len(values) == 9 else 0.0
        if corners.min() < 0 or corners.max() > 1:
            raise ValueError("corners must be between 0 and 1")
        sides = np.roll(corners, -1, axis=0) - corners
        after = np.roll(sides, -1, axis=0)
        if (sides[:, 0] * after[:, 1] - sides[:, 1] * after[:, 0]).min() < 1e-3:
            raise ValueError("the corners must form a four-sided shape, clockwise from the top left")
        return cls(corners, time)

    def __str__(self) -> str:
        return ",".join(f"{v:.5f}" for v in self.corners.ravel()) + f",{self.time:.3f}"


def proportions(corners: np.ndarray, width: float, height: float) -> float:
    """Width over height of the real screen, allowing for the angle it was filmed at."""
    f = _LENS * max(width, height)
    points = [np.array([(x - 0.5) * width / f, (y - 0.5) * height / f, 1.0]) for x, y in corners]
    a, b, d, c = points                          # top left, top right, bottom right, bottom left
    diagonal = np.cross(a, d)
    right = (diagonal @ c) / (np.cross(b, d) @ c) * b - a
    down = (diagonal @ b) / (np.cross(c, d) @ b) * c - a
    ratio = float(np.linalg.norm(right) / np.linalg.norm(down))
    nearest = min(SHAPES.values(), key=lambda s: abs(np.log(s / ratio)))
    return nearest if abs(np.log(nearest / ratio)) < 0.045 else ratio


def flat_size(marks: Marks, shape: str, width: int, height: int) -> tuple[int, int]:
    """Pixels needed to show the flattened screen without losing any detail."""
    corners = marks.corners * (width, height)
    top, right, bottom, left = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    ratio = SHAPES.get(shape) or proportions(marks.corners, width, height)
    tall = max(left, right, max(top, bottom) / ratio)
    return tuple(max(32, 2 * round(v / 2)) for v in (tall * ratio, tall))


def flat_info(info: ffmpeg.VideoInfo, corners: str, shape: str) -> ffmpeg.VideoInfo:
    """The video as it will be once the screen fills the picture."""
    if not corners:
        return info
    width, height = flat_size(Marks.parse(corners), shape, info.display_width, info.display_height)
    return dataclasses.replace(info, width=width, height=height, display_width=width, display_height=height)


def flatten(frame: np.ndarray, corners: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    source = corners * (frame.shape[1], frame.shape[0]) - 0.5
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]]) - 0.5
    matrix = cv2.getPerspectiveTransform(target.astype(np.float32), source.astype(np.float32))
    return cv2.warpPerspective(frame, matrix, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


# --- Finding and following the screen ------------------------------------------------

_ALONG = np.linspace(0.04, 0.96, 60)


def _edges(grey: np.ndarray, quad: np.ndarray, reach: float):
    """Look across each side for the place where the bright picture ends.

    Returns (offset outwards in pixels, whether one was found), both [4 sides, places along].
    """
    offsets = np.arange(-reach - 4, reach + 4.5, 0.5)
    following = np.roll(quad, -1, axis=0)
    direction = following - quad
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
    normal = np.stack([direction[:, 1], -direction[:, 0]], axis=1)
    base = quad[:, None] + (following - quad)[:, None] * _ALONG[None, :, None]
    places = base[:, :, None] + normal[:, None, None] * offsets[None, None, :, None]
    x, y = (places[..., i].reshape(4 * len(_ALONG), -1).astype(np.float32) for i in (0, 1))
    lines = cv2.remap(grey, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lines = cv2.blur(lines.reshape(4, len(_ALONG), -1).transpose(1, 2, 0), (1, 3)).transpose(2, 0, 1)
    outside = ((x < 0) | (y < 0) | (x > grey.shape[1] - 1) | (y > grey.shape[0] - 1)).reshape(lines.shape)

    total = np.cumsum(np.pad(lines, ((0, 0), (0, 0), (1, 0))), axis=2)
    span = 8                                     # compare 4 pixels either side
    inner = (total[..., span:-span] - total[..., :-2 * span]) / span
    outer = (total[..., 2 * span:] - total[..., span:-span]) / span
    drop = inner - outer                         # drop[k] is centered between samples span+k-1 and span+k
    drop[outside[..., span - 1:-span]] = 0
    best = drop.max(axis=2)
    # The picture has edges of its own. The screen's edge is the outermost strong one.
    strong = (drop >= 0.6 * best[..., None]) & (drop > 0)
    peak = drop.shape[2] - 1 - np.argmax(strong[..., ::-1], axis=2)
    for _ in range(2 * span):                    # climb from there to the local maximum
        near = np.stack([np.take_along_axis(drop, np.clip(peak + s, 0, drop.shape[2] - 1)[..., None], 2)[..., 0]
                         for s in (0, -1)], axis=0)
        step = near[1] > near[0]
        if not step.any():
            break
        peak = peak - step
    left, middle, right = (np.take_along_axis(drop, np.clip(peak + s, 0, drop.shape[2] - 1)[..., None], 2)[..., 0]
                           for s in (-1, 0, 1))
    bend = left - 2 * middle + right
    fine = np.where(bend < -1e-6, 0.5 * (left - right) / np.minimum(bend, -1e-6), 0).clip(-0.5, 0.5)
    found = (middle > 3.0) & (peak > 0) & (peak < drop.shape[2] - 1)
    return offsets[span] - 0.25 + (peak + fine) * 0.5, found, normal


def _adjust(grey: np.ndarray, quad: np.ndarray, reach: float) -> tuple[np.ndarray, float]:
    """Move the corners so that all sides lie on edges. Returns (corners, share of the sides seen)."""
    offset, found, normal = _edges(grey, quad, reach)
    found &= found.sum(axis=1, keepdims=True) >= 12
    seen = float(found.mean())
    if seen < 0.1:
        return quad, seen
    rows, wanted = np.zeros((found.sum(), 8)), offset[found]
    side, place = np.nonzero(found)
    share = _ALONG[place]
    for axis in (0, 1):
        rows[np.arange(len(side)), 2 * side + axis] = (1 - share) * normal[side, axis]
        rows[np.arange(len(side)), 2 * ((side + 1) % 4) + axis] = share * normal[side, axis]
    # A side in darkness says nothing. Assume then that the screen moved, turned and grew as a whole.
    around = quad - quad.mean(axis=0)
    around /= np.abs(around).max()
    whole = np.stack([np.tile([1, 0], 4), np.tile([0, 1], 4), around.ravel(),
                      np.stack([-around[:, 1], around[:, 0]], axis=1).ravel()], axis=1)
    basis, _ = np.linalg.qr(whole)
    prior = np.concatenate([0.7 * (np.eye(8) - basis @ basis.T), 0.05 * np.eye(8)])
    weight, change = np.ones(len(wanted)), np.zeros(8)
    for scale in (max(2.0, reach / 3), 2.0, 1.0, 0.7, 0.7):
        a = np.concatenate([rows * weight[:, None], prior])
        change = np.linalg.lstsq(a, np.concatenate([wanted * weight, np.zeros(16)]), rcond=None)[0]
        weight = 1 / np.sqrt(1 + ((rows @ change - wanted) / scale) ** 2)
    agree = np.abs(rows @ change - wanted) < 1.5
    return quad + change.reshape(4, 2), seen * float(agree.mean())


def _smooth_grey(frame: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
    return cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 0.8)


def _outline(grey: np.ndarray) -> tuple[np.ndarray | None, float]:
    """The best four-sided bright area in one picture, and how well its sides fit (0..1)."""
    height, width = grey.shape
    soft = cv2.GaussianBlur(grey, (0, 0), 3).clip(0, 255).astype(np.uint8)
    split, _ = cv2.threshold(soft, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, score = None, 0.0
    size = max(3, round(width * 0.03)) | 1
    for level in {round(split * k) for k in (1.0, 0.6, 0.35, 0.2)}:
        mask = np.pad((soft > max(4, level)).astype(np.uint8), size)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))[size:-size, size:-size]
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not shapes:
            continue
        hull = cv2.convexHull(max(shapes, key=cv2.contourArea))
        if cv2.contourArea(hull) < 0.05 * width * height:
            continue
        around = cv2.arcLength(hull, True)
        quad = next((q for e in np.arange(0.01, 0.12, 0.01) if len(q := cv2.approxPolyDP(hull, e * around, True)) <= 4),
                    None)
        if quad is None or len(quad) != 4:
            continue
        quad = quad.reshape(4, 2).astype(np.float64)
        center = quad.mean(axis=0)
        quad = quad[np.argsort(np.arctan2(*(quad - center).T[::-1]))]        # clockwise, as y points down
        quad = np.roll(quad, -int(np.argmin(quad.sum(axis=1))), axis=0)
        fit = 0.0
        for reach in (0.04, 0.02, 0.01):
            quad, fit = _adjust(grey, quad, reach * width)
        area = cv2.contourArea(quad.astype(np.float32)) / (width * height)
        if fit > score and 0.05 < area < 0.995:
            best, score = quad, fit
    return best, score


def _small_frames(info: ffmpeg.VideoInfo, start: float, duration: float) -> list[np.ndarray]:
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), start=start, duration=duration, grey_width=min(WIDTH, info.width))
    try:
        return list(decoder)
    finally:
        decoder.close()


def find(info: ffmpeg.VideoInfo, time: float) -> Marks | None:
    """Look for the screen at ``time``, or None when nothing clear is there."""
    begin = max(0.0, min(time, info.duration - 0.3))
    frames = _small_frames(info, begin, 0.3)
    if not frames:
        return None
    quad, score = _outline(_smooth_grey(frames[0]))
    if score < 0.6:
        # The scene may be dark here. The brightest moments of the whole video show more.
        moments = [f for i in range(10) for f in _small_frames(info, info.duration * (i + 0.5) / 10, 0.05)[:1]]
        bright, fit = _outline(_smooth_grey(np.max([*moments, *frames], axis=0)))
        if fit > max(0.45, score):
            quad, score = bright, fit
    if quad is None or score < 0.35:
        return None
    # Step inside by a hair, because the edge itself is blurred.
    quad = quad + (quad.mean(axis=0) - quad) * 0.004
    corners = ((quad + 0.5) / (frames[0].shape[1], frames[0].shape[0])).clip(0, 1)
    try:
        return Marks.parse(str(Marks(corners, time)))
    except ValueError:
        return None


class _Follower:
    """Keeps hold of the screen from frame to frame."""

    def __init__(self, info: ffmpeg.VideoInfo, marks: Marks):
        self._marks, self._quad = marks, None
        self._lost, self._rest = 0, np.zeros((4, 2))
        frames = _small_frames(info, max(0.0, min(marks.time, info.duration - 0.1)), 0.1)
        if frames:
            # Corners may be placed inside the edge on purpose, to crop. Keep that distance.
            size = np.array(frames[0].shape[1::-1])
            marked = marks.corners * size - 0.5
            edge, fit = marked, 0.0
            for reach in (0.03, 0.012):
                edge, fit = _adjust(_smooth_grey(frames[0]), edge, reach * size[0])
            if fit > 0.4 and np.abs(edge - marked).max() < 0.03 * size[0]:
                self._rest = (marked - edge) / size

    def __call__(self, grey: np.ndarray) -> np.ndarray:
        size = np.array(grey.shape[1::-1])
        if self._quad is None:
            self._quad = (self._marks.corners - self._rest) * size - 0.5
            self._lost = 1000
        # Search wider the longer it has been out of sight.
        far = min(0.10, 0.018 + 0.002 * self._lost) * size[0]
        quad = self._quad
        for reach in (far, far / 2, far / 4) if self._lost > 5 else (far, far / 3):
            quad, fit = _adjust(grey, quad, max(3.0, reach))
        if fit > 0.35 and np.abs(quad - self._quad).max() < 1.5 * far:
            self._quad, self._lost = quad, 0
        else:
            self._lost += 1
        return (self._quad + 0.5) / size + self._rest


def _settle(corners: np.ndarray, width: int) -> np.ndarray:
    """Hold perfectly still for a tripod. What is left of the measuring noise would show there."""
    middle = np.median(corners, axis=0)
    if np.percentile(np.abs(corners - middle).max(axis=(1, 2)), 95) * width < 0.6:
        return np.repeat(middle[None], len(corners), axis=0)
    return corners


# --- Flicker and bands ----------------------------------------------------------------

class _Bands:
    """Measures how the brightness of each row and column jumps around its recent average.

    A camera reads its sensor line by line, so a flickering light becomes bands across the
    picture. Whichever direction shows more of it is the one that gets corrected.
    """
    LINES, ACROSS = 135, 48

    def __init__(self, fps: float, corners: np.ndarray | None):
        self._reach = max(3, round(0.35 * fps))
        self._window: collections.deque = collections.deque()
        self._shot, self._last, self._corners = 0, None, corners
        self._next = 0                       # frame whose gains come next
        self._first = 0                      # frame at the left of the window
        self.rows: list[np.ndarray] = []
        self.columns: list[np.ndarray] = []

    def push(self, frame: np.ndarray):
        now = layout(frame)
        if self._last is not None and is_cut(self._last, now):
            self._shot += 1
        self._last = now
        views = []
        for picture in (frame, frame.transpose(1, 0, 2)):
            small = cv2.resize(np.ascontiguousarray(picture), (self.ACROSS, self.LINES), interpolation=cv2.INTER_AREA)
            views.append(np.log(small.astype(np.float32) + 4))
        self._window.append((self._shot, views))
        if len(self._window) > self._reach:
            self._measure()

    def flush(self):
        while self._next < self._first + len(self._window):
            self._measure()

    def _measure(self):
        while self._next - self._first > self._reach:
            self._window.popleft()
            self._first += 1
        at = self._next - self._first
        shot, own = self._window[at]
        self._next += 1
        weights, chosen = [], []
        for i, (other, views) in enumerate(self._window):
            if other == shot and abs(i - at) <= self._reach:
                weights.append(1 + np.cos(np.pi * (i - at) / (self._reach + 1)))
                chosen.append(views)
        for axis, store in ((0, self.rows), (1, self.columns)):
            average = sum(w * views[axis] for w, views in zip(weights, chosen)) / sum(weights)
            store.append(self._profile(own[axis], average, axis))

    def _profile(self, own: np.ndarray, average: np.ndarray, axis: int) -> np.ndarray:
        change = own - average
        useful = average.mean(axis=2) > np.log(16)
        if self._corners is not None:
            useful &= self._inside(axis)
        out = np.zeros((self.LINES, 3), np.float32)
        enough = useful.sum(axis=1) >= 6
        if enough.sum() < 8:
            return out
        # The median, ignoring what is not useful, which sorts to the end.
        ordered = np.sort(np.where(useful[..., None], change, np.inf)[enough], axis=1)
        many = useful.sum(axis=1)[enough]
        low, middle, high = (np.take_along_axis(ordered, np.repeat((many * part // 4)[:, None, None], 3, axis=2), axis=1)[:, 0] for part in (1, 2, 3))
        # Light changes a whole line alike. If its parts change very differently, that is the film.
        alike, apart = float((middle ** 2).mean()), float(((high - low) ** 2).mean())
        out[enough] = middle * (alike / (alike + 0.5 * apart + 1e-9))
        lines = np.arange(self.LINES)
        for c in range(3):                                # carry on into lines that are too dark to judge
            out[:, c] = np.interp(lines, lines[enough], out[enough, c])
        return _soften(out)

    def _inside(self, axis: int) -> np.ndarray:
        if not hasattr(self, "_mask"):
            mask = np.zeros((self.LINES, self.LINES), np.uint8)
            cv2.fillConvexPoly(mask, np.round(self._corners * self.LINES).astype(np.int32), 1)
            across = lambda m: cv2.resize(m, (self.ACROSS, self.LINES), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
            self._mask = across(mask), across(np.ascontiguousarray(mask.T))
        return self._mask[axis]

    def result(self) -> tuple[int, np.ndarray]:
        """(0 for rows or 1 for columns, gains as [frame, line, channel])."""
        both = [np.array(v, np.float32).reshape(-1, self.LINES, 3) for v in (self.rows, self.columns)]
        uneven = [np.abs(v - v.mean(axis=1, keepdims=True)).mean() if v.size else 0.0 for v in both]
        axis = int(uneven[1] > 1.3 * uneven[0])
        lines = both[axis]
        if len(lines):
            # Flicker is about as strong all the time. What goes far beyond the calm moments is action in the film.
            strength = np.sqrt((lines ** 2).mean(axis=(1, 2)))
            most = 2.5 * np.percentile(strength, 20)
            lines = lines * np.minimum(1, most / np.maximum(strength, 1e-6))[:, None, None].astype(np.float32)
        return axis, lines


def _soften(lines: np.ndarray) -> np.ndarray:
    kernel = np.array([0.06, 0.24, 0.4, 0.24, 0.06], np.float32)
    return np.stack([np.convolve(np.pad(c, 2, mode="edge"), kernel, "valid") for c in lines.T], axis=1)


# --- Both together ------------------------------------------------------------------------

class Correction:
    """What to do to each frame of a selection."""

    def __init__(self, size: tuple[int, int] | None, corners: np.ndarray | None,
                 bands: tuple[int, np.ndarray] | None, strength: float):
        self._size, self._corners, self._bands, self._strength = size, corners, bands, strength

    def save(self) -> dict[str, np.ndarray]:
        out = {"strength": np.array(self._strength)}
        if self._corners is not None:
            out |= {"size": np.array(self._size), "corners": self._corners}
        if self._bands:
            out |= {"axis": np.array(self._bands[0]), "lines": self._bands[1]}
        return out

    @classmethod
    def load(cls, data) -> "Correction":
        return cls(tuple(int(v) for v in data["size"]) if "size" in data else None, data["corners"] if "corners" in data else None,
                   (int(data["axis"]), data["lines"]) if "axis" in data else None, float(data["strength"]))

    def flat(self, index: int, frame: np.ndarray) -> np.ndarray:
        """Only straightened, for showing next to the finished picture."""
        if self._corners is None:
            return frame
        return flatten(frame, self._corners[min(index, len(self._corners) - 1)], self._size)

    def __call__(self, index: int, frame: np.ndarray) -> np.ndarray:
        if self._bands and len(self._bands[1]):
            axis, lines = self._bands
            change = lines[min(index, len(lines) - 1)]
            if np.abs(change).max() > 0.002:
                length = frame.shape[axis]
                at = (np.arange(length) + 0.5) / length * len(change) - 0.5
                gain = np.stack([np.interp(at, np.arange(len(change)), np.exp(-self._strength * change[:, c]))
                                 for c in range(3)], axis=1).astype(np.float32)
                gain = gain[:, None] if axis == 0 else gain[None]
                frame = _to_integer(frame.astype(np.float32) * gain, frame.dtype)
        return self.flat(index, frame)


_lights: dict[tuple, screenlight.Light | None] = {}
MOMENTS = 60


def spot(frame: np.ndarray, marks: Marks, follow: bool) -> np.ndarray:
    """Where the screen is in this one frame, if the camera moved a little."""
    if not follow:
        return marks.corners
    places, fit = marks.corners * frame.shape[1::-1] - 0.5, 0.0
    for reach in (0.06, 0.03, 0.012):
        places, fit = _adjust(_smooth_grey(frame), places, reach * frame.shape[1])
    places = (places + 0.5) / frame.shape[1::-1]
    return marks.corners if fit < 0.35 or np.abs(places - marks.corners).max() > 0.12 else places


def light(info: ffmpeg.VideoInfo, corners: str, follow: bool, on_progress: Callable[[float], None] = lambda _d: None) -> screenlight.Light | None:
    """Study the light and colors of a filmed screen at moments from all over the video."""
    try:
        state = os.stat(info.path)
        key = (repr(info), state.st_mtime_ns, state.st_size, corners, follow)
    except OSError:
        key = None
    if key in _lights:
        return _lights[key]
    marks = Marks.parse(corners) if corners else None
    count = max(1, min(MOMENTS, int(info.duration * float(info.fps))))

    def look(index: int) -> np.ndarray | None:
        time = info.duration * (index + 0.5) / count
        decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), start=time, duration=1.5 / float(info.fps), small_width=min(WIDTH // 2, info.width))
        try:
            frame = next(iter(decoder), None)
        finally:
            decoder.close()
        if frame is None or not marks:
            return frame
        places = spot(frame, marks, follow)
        # Stay clear of the edge, where the dark wall shines in.
        return flatten(frame, places + (places.mean(axis=0) - places) * 0.03, (320, 180))

    samples = []
    with ThreadPoolExecutor(4) as pool:
        for done, frame in enumerate(pool.map(look, range(count)), 1):
            on_progress(done / count)
            if frame is not None:
                samples.append(frame)
    found = screenlight.measure(samples)
    if key:
        while len(_lights) > 20:
            _lights.pop(next(iter(_lights)))
        _lights[key] = found
    return found


def measure(info: ffmpeg.VideoInfo, frames: Iterable[np.ndarray], fps: float, *, corners: str, shape: str,
            follow: bool, banding: float, on_frame: Callable[[int], None] = lambda _n: None) -> Correction:
    """Study small RGB copies of every frame, in order, and work out the corrections."""
    marks = Marks.parse(corners) if corners else None
    follower = _Follower(info, marks) if marks and follow else None
    bands = _Bands(fps, marks.corners if marks else None) if banding > 0 else None
    places = []
    for index, frame in enumerate(frames):
        if follower:
            places.append(follower(_smooth_grey(frame)))
        if bands:
            bands.push(frame)
        on_frame(index + 1)
    if bands:
        bands.flush()
    size = flat_size(marks, shape, info.display_width, info.display_height) if marks else None
    settled = _settle(np.array(places), WIDTH) if places else marks.corners[None] if marks else None
    return Correction(size, settled, bands.result() if bands else None, banding)
