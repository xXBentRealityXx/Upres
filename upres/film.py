"""Repairs damage on film and tape before anything is enlarged.

Dust, hairs and tape dropouts sit on a single frame. A spot counts as damage if the same place in
the scene looks different in the frame before *and* the frame after. A small thing that moves, such
as a ball, looks the same to that test, so every spot is also searched for nearby: what moves along
from one frame to the next is part of the scene and stays.

Scratches run from top to bottom at one place for many frames, so they are found within a frame,
by being thin, upright and unbroken.
"""

from __future__ import annotations

import collections
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .color import is_cut, layout
from .temporal import _Motion, _peak, _spatial_noise, _to_integer

REACH = 3          # frames to look ahead and back, as transfers often show a film frame more than once
WIDEST = 1920      # larger pictures are searched at this width
MOST_SPOTS = 400
EDGE = 0.3


def _grey(frame: np.ndarray) -> np.ndarray:
    """8-bit levels with decimals."""
    height, width = frame.shape[:2]
    if width > WIDEST:
        frame = cv2.resize(frame, (WIDEST, round(height * WIDEST / width)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.multiply(frame, 1.0, scale=255.0 / _peak(frame), dtype=cv2.CV_32F), cv2.COLOR_RGB2GRAY)


class _Seen:
    """A frame and what is worked out about it once."""

    def __init__(self, frame: np.ndarray):
        self.frame, self.grey, self.layout = frame, _grey(frame), layout(frame)
        factor = min(1.0, 720 / self.grey.shape[1])
        small = cv2.resize(self.grey, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else self.grey
        # Without specks, which would pull the measured motion along.
        self.small = cv2.medianBlur(cv2.convertScaleAbs(small), 5)
        self.soft = cv2.blur(small, (5, 5))

    def same_as(self, other: "_Seen") -> bool:
        """The same film frame shown again."""
        return self.soft.shape == other.soft.shape and cv2.norm(self.soft, other.soft, cv2.NORM_INF) < 6


class FilmRepair:
    """Gives frames back in order, a few later than they were put in."""

    def __init__(self, dust: float, scratches: float):
        self.dust, self.scratches = float(np.clip(dust, 0, 1)), float(np.clip(scratches, 0, 1))
        self.active = self.dust > 0 or self.scratches > 0
        self._window: collections.deque = collections.deque(maxlen=2 * REACH + 1)
        self._next = 0
        self._local = threading.local()
        self._workers = min(8, os.cpu_count() or 1)
        self._pool = ThreadPoolExecutor(self._workers) if self.active else None
        self._pending: collections.deque = collections.deque()

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        if not self.active:
            return [frame]
        if self.scratches > 0:
            frame = self._pool.submit(remove_scratches, frame, self.scratches)
        if self.dust <= 0:
            self._pending.append(frame)
            return self._collect(self._workers)
        if len(self._window) == self._window.maxlen:
            self._next -= 1
        self._window.append(self._pool.submit(self._look, frame))
        if len(self._window) - self._next > REACH:
            self._submit()
        return self._collect(self._workers)

    def flush(self) -> list[np.ndarray]:
        if self.dust > 0:
            while self._next < len(self._window):
                self._submit()
        return self._collect(0)

    def close(self):
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _look(frame) -> _Seen:
        return _Seen(frame if isinstance(frame, np.ndarray) else frame.result())

    def _submit(self):
        window = list(self._window)
        # Waiting here, and not in the pool, keeps its threads from waiting for each other.
        for seen in window:
            seen.result()
        self._pending.append(self._pool.submit(self._repair, [s.result() for s in window], self._next))
        self._next += 1

    def _collect(self, allowed: int) -> list[np.ndarray]:
        out = []
        while self._pending and (len(self._pending) > allowed or self._pending[0].done()):
            out.append(self._pending.popleft().result())
        return out

    def _repair(self, window: list[_Seen], index: int) -> np.ndarray:
        now = window[index]
        pair, around = _others(window, index)
        if len(pair) < 2:
            return now.frame
        if not hasattr(self._local, "motion"):
            self._local.motion = _Motion()
        return remove_dust(now, pair, around, self.dust, self._local.motion)


def _others(window: list[_Seen], index: int) -> tuple[list[_Seen], bool]:
    """The nearest frame on each side that shows another moment of the same scene, or two on one side.

    Also says whether they are on either side.
    """
    sides = []
    for step in (-1, 1):
        found, i = [], index
        while 0 <= i + step < len(window) and not is_cut(window[i].layout, window[i + step].layout):
            i += step
            if not window[i].same_as(found[-1] if found else window[index]):
                found.append(window[i])
        sides.append(found)
    before, after = sides
    return ([before[0], after[0]], True) if before and after else ((before or after)[:2], False)


# --- Dust, hairs and dropouts ----------------------------------------------------------------

def remove_dust(now: _Seen, pair: list[_Seen], around: bool, strength: float, motion: _Motion) -> np.ndarray:
    grey = now.grey
    height, width = grey.shape
    moved, maps = [], []
    for other in pair:
        flow = motion.flow(now.small, other.small)
        x, y = motion.maps(flow, width, height)
        picture = cv2.remap(other.grey, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Old film flickers. Take away differences in brightness that are spread out.
        gap = np.clip(grey - picture, -20, 20)
        side = max(9, width // 12) | 1
        moved.append(picture + cv2.blur(gap, (side, side)))
        maps.append(flow)

    # How far a pixel is outside of everything seen at that place, give or take a pixel.
    kernel = np.ones((3, 3), np.uint8)
    lowest = cv2.erode(cv2.min(*moved), kernel)
    highest = cv2.dilate(cv2.max(*moved), kernel)
    outside = cv2.max(cv2.subtract(grey, highest), cv2.subtract(lowest, grey))
    limit = max(26 - 18 * strength, (7 - 3 * strength) * _spatial_noise(grey))
    spots = outside > limit
    if not spots.any():
        return now.frame
    if spots.mean() > 0.05:      # a flash, or motion that could not be followed
        return now.frame

    # Spots fade out at the edges, so let them grow into what is still clearly different.
    nearest = cv2.min(cv2.absdiff(grey, moved[0]), cv2.absdiff(grey, moved[1]))
    wide = cv2.dilate(spots.astype(np.uint8), kernel, iterations=2) & (nearest > limit * 0.4).astype(np.uint8) | spots.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    if count - 1 > MOST_SPOTS:
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:MOST_SPOTS] + 1
    else:
        order = range(1, count)
    fill = [np.zeros((height, width), np.uint8) for _ in pair]
    trust = 0.2 + 0.3 * strength
    thickest = max(2.5, width * (0.004 + 0.008 * strength))   # half of it, really. Hairs and dropouts are long, not thick.
    for spot in order:
        x, y, w, h, area = stats[spot]
        if area > 0.02 * height * width:
            continue
        box = slice(max(0, y - 3), y + h + 3), slice(max(0, x - 3), x + w + 3)
        shape = (labels[box] == spot).astype(np.uint8)
        if cv2.distanceTransform(cv2.copyMakeBorder(shape, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3).max() > thickest:
            continue
        # Damage stands out alone. Beside moving things, where they cover and uncover what is behind,
        # the surroundings do not match either, and the other two frames do not agree.
        ring = cv2.dilate(shape, np.ones((5, 5), np.uint8)) - cv2.dilate(shape, kernel)
        fits = [cv2.mean(cv2.absdiff(grey[box], m[box]), ring)[0] for m in moved]
        depth = cv2.mean(nearest[box], shape)[0]
        if max(fits) > trust * depth or cv2.mean(cv2.absdiff(moved[0][box], moved[1][box]), shape)[0] > trust * depth:
            continue
        if _moves(now, pair, around, maps, moved, box, shape, depth, 0.75 - 0.35 * strength):
            continue
        target = fill[int(np.argmin(fits))][box]
        cv2.bitwise_or(target, shape, target)

    result = now.frame
    full_h, full_w = result.shape[:2]
    for mask, other, flow in zip(fill, pair, maps):
        if not mask.any():
            continue
        mask = cv2.dilate(mask, kernel, iterations=2)
        left, top, w, h = cv2.boundingRect(mask)
        weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)
        if weight.shape != (full_h, full_w):
            weight = cv2.resize(weight, (full_w, full_h), interpolation=cv2.INTER_LINEAR)
        x, y = motion.maps(flow, full_w, full_h)
        picture = cv2.remap(other.frame, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        # Match the brightness around each spot, again because of flicker.
        cover = cv2.dilate(mask, kernel, iterations=3)
        if cover.shape != (full_h, full_w):
            cover = cv2.resize(cover, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        side = max(9, full_w // 40) | 1
        clear = (1 - cover).astype(np.float32)
        gap = cv2.subtract(now.frame, picture, dtype=cv2.CV_32F) * clear[..., None]
        near = cv2.divide(cv2.blur(gap, (side, side)), cv2.merge([cv2.max(cv2.blur(clear, (side, side)), 0.02)] * 3))
        picture = picture.astype(np.float32) + near
        result = _to_integer(result.astype(np.float32) + (picture - result.astype(np.float32)) * np.clip(weight, 0, 1)[..., None], now.frame.dtype)
    return result


def _moves(now: _Seen, pair: list[_Seen], around: bool, flows: list[np.ndarray], moved: list[np.ndarray],
           box, shape: np.ndarray, depth: float, closeness: float) -> bool:
    """Whether the spot is also there in the other two frames, somewhere else and in step with its motion.

    Finding it at unrelated places means nothing, as many specks look alike. Between two frames on
    either side it must have come from one direction and gone on in the other. And where it was, there
    must be something else by now: a bright pebble that is always there is not where a speck came from.
    """
    height, width = now.grey.shape
    patch = now.grey[box]
    h, w = patch.shape
    reach = max(12, width // 24)
    if h > height // 2 or w > width // 2:
        return False
    # The edge counts for less, because what is behind a moving thing changes.
    mask = cv2.max(shape.astype(np.float32), cv2.dilate(shape, np.ones((3, 3), np.uint8)).astype(np.float32) * EDGE)
    costs = []
    for other, flow, aligned in zip(pair, flows, moved):
        fy, fx = flow.shape[0] / height, flow.shape[1] / width
        # Where the surroundings went, so that the search is about the motion of the spot itself.
        ys, xs = slice(int(box[0].start * fy), int((box[0].start + h) * fy) + 1), slice(int(box[1].start * fx), int((box[1].start + w) * fx) + 1)
        shift = np.median(flow[ys, xs].reshape(-1, 2), axis=0) / (fx, fy)
        left, top = round(box[1].start + shift[0]) - reach, round(box[0].start + shift[1]) - reach
        x0, y0, x1, y1 = left, top, left + w + 2 * reach, top + h + 2 * reach
        area = other.grey[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        area = _cut_out(other.grey, x0, y0, x1, y1, -255)
        if area is None:
            return False
        cost = np.nan_to_num(cv2.matchTemplate(area, patch, cv2.TM_SQDIFF, mask=mask), nan=1e12, posinf=1e12)
        x0, y0 = box[1].start - reach, box[0].start - reach
        changed = _cut_out(cv2.absdiff(now.grey[max(0, y0):y0 + h + 2 * reach, max(0, x0):x0 + w + 2 * reach],
                                       aligned[max(0, y0):y0 + h + 2 * reach, max(0, x0):x0 + w + 2 * reach]),
                           min(0, x0), min(0, y0), min(0, x0) + w + 2 * reach, min(0, y0) + h + 2 * reach, 0)
        elsewhere = cv2.dilate(cv2.matchTemplate(changed, shape.astype(np.float32), cv2.TM_CCORR), np.ones((3, 3), np.uint8))
        cost[elsewhere < 0.25 * depth * shape.sum()] += 1e9
        costs.append(cost)
    still = sum((((a - patch) * mask) ** 2).sum() for a in (moved[0][box], moved[1][box]))
    if around:
        first, second = costs[0], costs[1][::-1, ::-1]
    else:   # both on one side: twice the time, twice the way
        half = reach // 2
        first, second = costs[0][reach - half:reach + half + 1, reach - half:reach + half + 1], costs[1][reach % 2::2, reach % 2::2]
        first = first[:second.shape[0], :second.shape[1]]
        second = second[:first.shape[0], :first.shape[1]]
    # Motion is not perfectly even, so allow for a little difference.
    slack = np.ones((max(3, reach // 6) | 1,) * 2, np.uint8)
    together = first + cv2.erode(np.ascontiguousarray(second), slack)
    return float(together.min()) < closeness * float(still)


def _cut_out(picture: np.ndarray, x0: int, y0: int, x1: int, y1: int, outside: float) -> np.ndarray | None:
    """Part of a picture that may stick out of it."""
    height, width = picture.shape
    part = picture[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if part.size == 0:
        return None
    return cv2.copyMakeBorder(part, max(0, -y0), max(0, y1 - height), max(0, -x0), max(0, x1 - width), cv2.BORDER_CONSTANT, value=outside)


# --- Scratches -------------------------------------------------------------------------------

def remove_scratches(frame: np.ndarray, strength: float) -> np.ndarray:
    height, width = frame.shape[:2]
    lines = find_scratches(cv2.cvtColor(cv2.multiply(frame, 1.0, scale=255.0 / _peak(frame), dtype=cv2.CV_32F), cv2.COLOR_RGB2GRAY), strength)
    if not lines:
        return frame
    out = frame.astype(np.float32)
    for left, right in lines:
        # Two pixels on each side stand for the picture without the scratch.
        a, b = max(0, left - 5), min(width, right + 6)
        strip = out[:, a:b]
        at = np.arange(a, b)
        beside = (at < left - 2) | (at > right + 2)
        if beside[:left - a].sum() == 0 or beside[right + 1 - a:].sum() == 0:
            continue
        before, after = strip[:, at < left - 2].mean(axis=1), strip[:, at > right + 2].mean(axis=1)
        inside = slice(left - 2 - a, right + 3 - a)
        part = np.linspace(0, 1, right - left + 7)[1:-1][None, :, None]
        expected = (before[:, None] * (1 - part) + after[:, None] * part).astype(np.float32)
        # Much of a scratch lets the picture through, so take away only what runs along it.
        added = strip[:, inside] - expected
        tall = max(5, height // 30) | 1
        # Each column by itself, as the scratch is stronger in the middle.
        columns = [cv2.medianBlur(np.ascontiguousarray(c), 5).reshape(height) for c in added.reshape(height, -1).T]
        steady = cv2.blur(np.stack(columns, axis=1).reshape(added.shape), (1, tall), borderType=cv2.BORDER_REFLECT)
        rest = added - steady
        most = 8 * _peak(frame) / 255
        strip[:, inside] = expected + np.clip(rest, -most, most)
    return _to_integer(out, frame.dtype)


def find_scratches(grey: np.ndarray, strength: float) -> list[tuple[int, int]]:
    """First and last column of each scratch in a picture with 8-bit levels."""
    height, width = grey.shape
    thickest = max(3, width // 240)
    # What stands out from the columns on both sides, by the same sign.
    reach = thickest + 1
    sides = [np.roll(grey, reach, axis=1), np.roll(grey, -reach, axis=1)]
    bright = grey - np.maximum(*sides)
    dark = np.minimum(*sides) - grey
    noise = max(0.6, _spatial_noise(grey))
    # In every part of the height it must be there, which edges of things in the scene hardly ever are.
    parts = np.array_split(np.arange(height), 12)
    lines = []
    for stands_out in (bright, dark):
        clipped = np.clip(stands_out, -4 * noise - 8, 4 * noise + 8)
        by_part = np.stack([clipped[p].mean(axis=0) for p in parts])
        limit = max(1.2, (1.6 - 0.8 * strength) * noise)
        wanted = np.ceil(len(parts) * (0.95 - 0.25 * strength))
        found = (np.median(by_part, axis=0) > limit) & ((by_part > limit * 0.5).sum(axis=0) >= wanted)
        found[:reach + 2] = found[-reach - 2:] = False
        edges = np.flatnonzero(np.diff(np.concatenate([[0], found.astype(np.int8), [0]])))
        lines += [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a <= thickest]
    return sorted(lines)
