"""Processing that looks at neighbouring frames, plus finishing touches.

Video restoration beats image restoration because the same scene detail appears in many
frames, each with different noise. Both classes here use optical flow to line frames up
before combining them, so moving objects do not leave trails.
"""

from __future__ import annotations

import collections
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import cv2
import numpy as np

from . import strips


def _peak(frame: np.ndarray) -> float:
    return 255.0 if frame.dtype == np.uint8 else 65535.0


def _to_integer(image: np.ndarray, dtype) -> np.ndarray:
    """Round and saturate a float image, using OpenCV's threaded conversion."""
    return cv2.add(image, 0.0, dtype=cv2.CV_8U if dtype == np.uint8 else cv2.CV_16U)


def _luma8(frame: np.ndarray, width: int) -> np.ndarray:
    """Small 8-bit greyscale copy, used only for motion estimation."""
    if frame.shape[1] > width:
        frame = cv2.resize(frame, (width, max(16, round(frame.shape[0] * width / frame.shape[1]))),
                           interpolation=cv2.INTER_AREA)
    if frame.dtype != np.uint8:
        frame = cv2.convertScaleAbs(frame, alpha=1 / 257)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


class _Motion:
    """Dense optical flow. ``warp`` pulls another frame into alignment with the current one."""

    WIDTH = 960

    def __init__(self):
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._grid = None

    def flow(self, current: np.ndarray, other: np.ndarray) -> np.ndarray:
        if min(current.shape) < 32:
            return np.zeros((*current.shape, 2), np.float32)
        return self._dis.calc(current, other, None)

    def maps(self, flow: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid[0].shape != (height, width):
            self._grid = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        scale = (width / flow.shape[1], height / flow.shape[0])
        flow = _settled(flow)
        if flow.shape[:2] != (height, width):
            flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        return self._grid[0] + flow[..., 0] * scale[0], self._grid[1] + flow[..., 1] * scale[1]


def _settled(flow: np.ndarray) -> np.ndarray:
    """Ignores jitter below a tenth of a pixel: resampling static areas would only soften them."""
    still = (np.abs(flow).max(axis=2) < 0.1)
    if still.any():
        flow = flow.copy()
        flow[still] = 0
    return flow


def _scaled(flow: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """The flow with distances in pixels of ``frame``."""
    return _settled(flow) * np.array([frame.shape[1] / flow.shape[1], frame.shape[0] / flow.shape[0]], np.float32)


class _Moved:
    """Pulls another frame into alignment, strip by strip."""

    def __init__(self, flow: np.ndarray, other: np.ndarray):
        height, width = other.shape[:2]
        self._other, self._flow = other, strips.Enlarged(_scaled(flow, other), width, height)
        self._across = np.zeros((1, width, 2), np.float32)
        self._across[0, :, 0] = np.arange(width)

    def rows(self, top: int, bottom: int) -> np.ndarray:
        places = self._flow.rows(top, bottom) + self._across
        places[..., 1] += np.arange(top, bottom, dtype=np.float32)[:, None]
        return cv2.remap(self._other, places, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _spatial_noise(luma: np.ndarray) -> float:
    """Noise estimate in 8-bit levels, taken from the flattest parts of the picture."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
    residual = np.abs(cv2.filter2D(luma.astype(np.float32), -1, kernel))
    blocks = cv2.resize(residual, (max(1, luma.shape[1] // 16), max(1, luma.shape[0] // 16)),
                        interpolation=cv2.INTER_AREA)
    return float(np.percentile(blocks, 25)) * 1.2533


class TemporalDenoiser:
    """Averages each pixel with the same scene point in nearby frames.

    A neighbour only contributes where, after motion compensation, it matches to within the
    measured noise level. Anything else (occlusions, bad flow, scene cuts) gets no weight.

    Frames are independent of each other, so several are worked on at once.
    """

    def __init__(self, strength: float, card: Callable | None = None):
        """``card`` is an ``oncard.Denoise``."""
        self.strength, self._card = float(np.clip(strength, 0, 1)), card
        self.radius = 0 if self.strength <= 0 else 1 if self.strength < 0.35 else 2 if self.strength < 0.8 else 3
        self._window: collections.deque = collections.deque(maxlen=2 * self.radius + 1)
        self._next = 0   # index within the window of the next frame to emit
        self._local = threading.local()
        self._workers = min(8, os.cpu_count() or 1)
        self._pool = ThreadPoolExecutor(self._workers) if self.radius else None
        self._pending: collections.deque = collections.deque()

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        if not self.radius:
            return [frame]
        if len(self._window) == self._window.maxlen:
            self._next -= 1
        self._window.append((frame, _luma8(frame, _Motion.WIDTH)))
        if len(self._window) - self._next > self.radius:
            self._submit()
        return self._collect(self._workers)

    def flush(self) -> list[np.ndarray]:
        while self._next < len(self._window):
            self._submit()
        return self._collect(0)

    def close(self):
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _submit(self):
        index = self._next
        self._next += 1
        neighbours = [w for i, w in enumerate(self._window) if i != index and abs(i - index) <= self.radius]
        self._pending.append(self._pool.submit(self._merge, *self._window[index], neighbours))

    def _collect(self, allowed: int) -> list[np.ndarray]:
        """Finished frames in order, waiting only when more than ``allowed`` are in flight."""
        out = []
        while self._pending and (len(self._pending) > allowed or self._pending[0].done()):
            out.append(self._pending.popleft().result())
        return out

    def _merge(self, frame, luma, neighbours) -> np.ndarray:
        if not neighbours:
            return frame
        if not hasattr(self._local, "motion"):
            self._local.motion = _Motion()
        motion = self._local.motion
        flows = [motion.flow(luma, other_luma) for _, other_luma in neighbours]
        others, limit = [other for other, _ in neighbours], 3.0 * _spatial_noise(luma) + 0.6
        here = lambda: self._average(motion, frame, others, flows, limit)  # noqa: E731
        if self._card and len(others) == 2 * self.radius:
            return self._card(here, frame, others, [_scaled(flow, frame) for flow in flows], limit, self.strength)
        return here()

    def _average(self, motion: _Motion, frame, others, flows, limit) -> np.ndarray:
        height, width = frame.shape[:2]
        to_levels = 255.0 / _peak(frame)
        aligned, differences = [], []
        for other, flow in zip(others, flows):
            x, y = motion.maps(flow, width, height)
            moved = cv2.remap(other, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            gap = cv2.transform(cv2.absdiff(frame, moved).astype(np.float32),
                                np.full((1, 3), to_levels / 3, np.float32))
            differences.append(cv2.blur(gap, (7, 7)))
            aligned.append(moved)

        # What aligned frames typically differ by *is* the noise, whatever its character. The
        # spatial estimate caps it so that failed alignment is not mistaken for noise.
        typical = float(np.median([np.percentile(d[::4, ::4], 40) for d in differences]))
        level = min(typical, limit)
        full = max(level, 0.3) * (1.0 + 0.5 * self.strength)
        none = full * (1.4 + 0.8 * self.strength)

        total = np.ones((height, width), np.float32)
        result = frame.astype(np.float32)
        for moved, difference in zip(aligned, differences):
            weight = np.clip((none - difference) / (none - full), 0, 1) * min(1.0, 0.4 + self.strength)
            total += weight
            result = cv2.accumulateProduct(moved.astype(np.float32), cv2.merge([weight] * 3), result)
        result = cv2.divide(result, cv2.merge([total] * 3))
        return _to_integer(result, frame.dtype)


class FlickerReducer:
    """Steadies AI-generated texture, which otherwise shimmers from frame to frame.

    Networks treat every frame separately, so invented detail changes at random. This blends
    in the previous *output*, moved along the motion of the *source*, limited to values that
    are plausible in the current frame.
    """

    def __init__(self, strength: float, card: Callable | None = None):
        """``card`` is an ``oncard.Flicker``."""
        self.strength, self._card = float(np.clip(strength, 0, 1)) * 0.75, card
        self._motion = _Motion()
        self._previous = None

    def __call__(self, source: np.ndarray, output: np.ndarray) -> np.ndarray:
        if self.strength <= 0:
            return output
        luma = _luma8(source, _Motion.WIDTH)
        if self._previous is None or self._previous[1].shape != output.shape:
            self._previous = (luma, output)
            return output
        old_luma, old_output = self._previous
        flow = self._motion.flow(luma, old_luma)
        x, y = self._motion.maps(flow, luma.shape[1], luma.shape[0])
        error = cv2.absdiff(luma, cv2.remap(old_luma, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        error = cv2.blur(error.astype(np.float32), (5, 5))
        weight = np.clip(1.0 - (error - 2.0) / 6.0, 0, 1) * self.strength
        if weight.mean() < 0.15 * self.strength:  # almost nothing matches: a cut
            self._previous = (luma, output)
            return output

        here = lambda: self._steadied(output, old_output, flow, weight)  # noqa: E731
        result = self._card(here, output, old_output, _scaled(flow, output), weight) if self._card else here()
        self._previous = (luma, result)
        return result

    @staticmethod
    def _steadied(output: np.ndarray, old_output: np.ndarray, flow: np.ndarray, weight: np.ndarray) -> np.ndarray:
        height, width = output.shape[:2]
        moved, weights = _Moved(flow, old_output), strips.Enlarged(weight, width, height)
        kernel, result = np.ones((5, 5), np.uint8), np.empty_like(output)

        def work(top: int, bottom: int):
            before = min(top, 2)
            around, rows = output[top - before:bottom + 2], slice(before, before + bottom - top)
            old = cv2.min(cv2.max(moved.rows(top, bottom), cv2.erode(around, kernel)[rows]), cv2.dilate(around, kernel)[rows])
            result[top:bottom] = blend(output[top:bottom], old, weights.rows(top, bottom))

        strips.each(output.shape, output.itemsize, work)
        return result


def blend(a: np.ndarray, b: np.ndarray, weight) -> np.ndarray:
    """``a`` where weight is 0, ``b`` where weight is 1."""
    if np.isscalar(weight):
        return cv2.addWeighted(a, 1.0 - weight, b, float(weight), 0)
    if a.dtype == np.uint8:
        return cv2.blendLinear(a, b, 1.0 - weight, weight)
    change = cv2.multiply(cv2.subtract(b, a, dtype=cv2.CV_32F), cv2.merge([weight] * 3))
    return cv2.add(a, change, dtype=cv2.CV_16U)


def resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    shrinking = width <= frame.shape[1] and height <= frame.shape[0]
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4)


def sharpen(frame: np.ndarray, strength: float) -> np.ndarray:
    """Unsharp mask that may not overshoot its surroundings, so edges gain no halos."""
    if strength <= 0:
        return frame
    sharp = cv2.addWeighted(frame, 1 + 1.5 * strength, cv2.GaussianBlur(frame, (0, 0), 1.2), -1.5 * strength, 0)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.min(cv2.max(sharp, cv2.erode(frame, kernel)), cv2.dilate(frame, kernel))


class Grain:
    """Adds fine film grain, which hides banding and the waxy look of AI output."""

    def __init__(self, strength: float, width: int, height: int):
        self.strength = strength
        if strength > 0:
            noise = np.random.default_rng(7).standard_normal((height + 64, width + 64), np.float32)
            noise = cv2.GaussianBlur(noise, (0, 0), max(0.5, height / 2160))
            self._field = noise / noise.std() * (6.0 * strength)

    def __call__(self, frame: np.ndarray, index: int = 0) -> np.ndarray:
        """The grain of a frame depends only on its ``index``."""
        if self.strength <= 0:
            return frame
        height, width = frame.shape[:2]
        random = np.random.default_rng((7, index))
        y, x = random.integers(0, 64, 2)
        field = self._field[y:y + height, x:x + width]
        if random.random() < 0.5:
            field = -field
        noise = cv2.merge([field * (_peak(frame) / 255.0)] * 3)
        return cv2.add(frame, noise, dtype=cv2.CV_8U if frame.dtype == np.uint8 else cv2.CV_16U)
