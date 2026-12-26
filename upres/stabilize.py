"""Steadies a shaky camera: measure its path, smooth the path, move each frame onto it."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from .color import is_cut, layout

WIDTH = 640         # size at which the camera's movement is measured


def camera_motion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How the view moved from ``a`` to ``b``: x and y in widths, turn in radians, log of zoom."""
    still = np.zeros(4)
    points = cv2.goodFeaturesToTrack(a, 400, 0.01, 8)
    if points is None or len(points) < 12:
        return still
    options = {"winSize": (21, 21), "maxLevel": 4}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **options)
    good = (found & found_back).ravel().astype(bool) & (np.abs(back - points).reshape(-1, 2).max(axis=1) < 0.7)
    if good.sum() < 12:
        return still
    center = np.array([a.shape[1] / 2, a.shape[0] / 2])
    before, after = (p.reshape(-1, 2)[good] - center for p in (points, moved))
    matrix, inside = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC, ransacReprojThreshold=1.0,
                                                 maxIters=1000, confidence=0.995)
    if matrix is None or inside.sum() < max(10, 0.2 * good.sum()):
        return still
    turn, zoom = np.arctan2(matrix[1, 0], matrix[0, 0]), np.hypot(matrix[0, 0], matrix[1, 0])
    return np.array([matrix[0, 2] / a.shape[1], matrix[1, 2] / a.shape[1], turn, np.log(zoom)])


def _smooth(path: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian average over time. The path is continued past its ends, not flattened there."""
    reach = min(int(3 * sigma) + 1, len(path) - 1)
    if reach < 1:
        return path.copy()
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    first, last = 2 * path[0] - path[reach:0:-1], 2 * path[-1] - path[-2:-reach - 2:-1]
    longer = np.concatenate([first, path, last])
    return np.stack([np.convolve(column, kernel, "valid") for column in longer.T], axis=1)


def _transform(change: np.ndarray, zoom: float, width: float, height: float) -> np.ndarray:
    """2 x 3 matrix that applies a correction and zoom about the center of the picture."""
    x, y, turn, log_zoom = change
    s = zoom * np.exp(log_zoom)
    c, d = s * np.cos(turn), s * np.sin(turn)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    return np.array([[c, -d, cx + zoom * x * width - c * cx + d * cy],
                     [d, c, cy + zoom * y * width - d * cx - c * cy]])


def _covers(changes: np.ndarray, zoom: float, aspect: float) -> np.ndarray:
    """For each correction, whether the moved picture still fills the frame."""
    x, y, turn, log_zoom = changes.T
    s = zoom * np.exp(log_zoom)
    inside = np.ones(len(changes), bool)
    for cx, cy in ((-0.5, -0.5 * aspect), (0.5, -0.5 * aspect), (-0.5, 0.5 * aspect), (0.5, 0.5 * aspect)):
        px, py = cx - zoom * x, cy - zoom * y
        u, v = (np.cos(turn) * px + np.sin(turn) * py) / s, (np.cos(turn) * py - np.sin(turn) * px) / s
        inside &= (np.abs(u) <= 0.5) & (np.abs(v) <= 0.5 * aspect)
    return inside


def plan(motions: np.ndarray, cuts: list[int], fps: float, strength: float, aspect: float) -> list[tuple]:
    """(correction, zoom) for every frame. ``motions[i]`` leads from frame i - 1 to frame i."""
    result: list[tuple] = []
    limit = 1.03 + 0.17 * strength
    for start, end in zip([0, *cuts], [*cuts, len(motions)]):
        steps = motions[start:end].copy()
        steps[0] = 0
        path = steps.cumsum(axis=0)
        changes = _smooth(path, max(1.0, fps * (0.2 + 1.0 * strength))) - path
        if np.abs(changes).max() < 2e-4:          # already on a tripod
            result += [(np.zeros(4), 1.0)] * len(changes)
            continue
        zoom = next((z for z in np.arange(1.0, limit, 0.005) if _covers(changes, z, aspect).all()), limit)
        # Where even the largest crop is not enough, correct less, easing in and out of it.
        amount = np.zeros(len(changes))
        for step in np.linspace(0, 1, 41):
            amount[_covers(changes * step, zoom, aspect)] = step
        if amount.min() < 1:
            reach = max(1, round(fps * 0.4))
            padded = np.pad(amount, 2 * reach, mode="edge")
            lowest = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).min(axis=1)
            amount = np.convolve(lowest, np.ones(2 * reach + 1) / (2 * reach + 1), "valid")
        result += [(change * a, float(zoom)) for change, a in zip(changes, amount)]
    return result


class Stabilizer:
    """Holds the corrections for a run of frames, and applies them."""

    def __init__(self, corrections: list[tuple]):
        self._corrections = corrections

    @classmethod
    def measure(cls, frames, fps: float, strength: float, on_frame: Callable[[int], None] = lambda _n: None):
        """``frames`` yields small greyscale pictures of every frame, in order."""
        motions, cuts, previous, arrangement, shape = [], [], None, None, (9, 16)
        for index, frame in enumerate(frames):
            now = layout(frame)
            if previous is None:
                motions.append(np.zeros(4))
            elif is_cut(arrangement, now):
                cuts.append(index)
                motions.append(np.zeros(4))
            else:
                motions.append(camera_motion(previous, frame))
            previous, arrangement, shape = frame, now, frame.shape
            on_frame(index + 1)
        if not motions:
            return cls([])
        return cls(plan(np.array(motions), cuts, fps, strength, shape[0] / shape[1]))

    def save(self) -> dict[str, np.ndarray]:
        return {"changes": np.array([c for c, _ in self._corrections]).reshape(-1, 4), "zooms": np.array([z for _, z in self._corrections])}

    @classmethod
    def load(cls, data) -> "Stabilizer":
        return cls([(change, float(zoom)) for change, zoom in zip(data["changes"], data["zooms"])])

    def __call__(self, index: int, picture: np.ndarray) -> np.ndarray:
        if index >= len(self._corrections):
            index = len(self._corrections) - 1
        if index < 0 or self._corrections[index][1] == 1.0:
            return picture
        height, width = picture.shape[:2]
        matrix = _transform(*self._corrections[index], width, height)
        return cv2.warpAffine(picture, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
