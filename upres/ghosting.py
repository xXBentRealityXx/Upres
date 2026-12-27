"""Takes ghosting out: trails, and double images.

Heavy noise reduction, cheap conversions between frame rates, and cameras that film a screen all
leave part of a neighbouring frame in the picture. So what is seen is a mix of real frames, and
the real one comes back by taking the right share of the other one away again.

The share can be read off the picture. Where something moved, its edges in the frame before
should be gone. If all of them are still there at 30% of their strength, then 30% of that frame
is left. Without ghosting the most common answer is 0%, and the frame stays exactly as it is.
"""

from __future__ import annotations

import collections
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import rhythm, smear
from .color import is_cut, layout
from .temporal import _peak, _to_integer

REACH = 10          # frames to look ahead
CONTEXT = 20        # frames before that are worth having seen
_NEAR = 3           # frames on either side that a film frame is put together from
WIDEST = 960        # larger pictures are measured at this width
MOST = 0.68         # taking more than this away would leave mostly noise
_LEAST = 0.06       # smaller shares are not worth it
_CLEAR = 6.0        # how much an answer must stand out, in standard deviations
_GAMMA = 2.2        # cameras mix light, computers mix the numbers that stand for it

_BANDS, _BINS, _FROM, _TO = 8, 64, -0.8, 1.12
_WIDTH = (_TO - _FROM) / _BINS
_CENTERS = _FROM + (np.arange(_BINS) + 0.5) * _WIDTH
_SLOPES = np.linspace(-0.8, 0.8, 21)
_HEIGHTS = (np.arange(_BANDS) + 0.5) / _BANDS - 0.5


def _bell(width: float) -> np.ndarray:
    bell = np.exp(-0.5 * (np.arange(-12, 13) / width) ** 2)
    return bell / bell.sum()


_NARROW, _BROAD = _bell(1.3), _bell(6.0)


@dataclass(frozen=True)
class Share:
    """How much of another frame there is halfway down the picture, how that changes from top to
    bottom, because many cameras read a picture in that order, and how clear this is."""
    amount: float = 0.0
    slope: float = 0.0
    clear: float = 0.0

    @property
    def found(self) -> bool:
        return self.amount > _LEAST and self.clear > (_CLEAR if self.amount > 0.12 else 1.5 * _CLEAR)

    @property
    def none(self) -> bool:
        """There clearly is no ghosting, in contrast to a picture that does not tell."""
        return self.clear > _CLEAR and abs(self.amount) <= _LEAST


def _detail(light: np.ndarray) -> np.ndarray:
    """Differences between pixels, across and down."""
    soft = cv2.GaussianBlur(light, (0, 0), 0.7)
    corner = soft[2:, 2:]
    return np.stack([corner - soft[2:, :-2], corner - soft[:-2, 2:]])


def _light(frame: np.ndarray) -> np.ndarray:
    """Brightness from 0 to 1, in a size that is quick to measure."""
    height, width = frame.shape[:2]
    if width > WIDEST:
        frame = cv2.resize(frame, (WIDEST, max(16, round(height * WIDEST / width))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.multiply(frame, 1.0, scale=1.0 / _peak(frame), dtype=cv2.CV_32F), cv2.COLOR_RGB2GRAY)


class _Seen:
    """A frame and what is worked out about it once."""

    def __init__(self, frame: np.ndarray):
        self.frame, self.light, self.layout = frame, _light(frame), layout(frame)
        self.soft = cv2.blur(self.light, (5, 5))
        self.small: np.ndarray | None = None
        self._details: dict[bool, np.ndarray] = {}

    def full(self, linear: bool) -> np.ndarray:
        """The whole frame from 0 to 1, as light or as numbers that stand for it."""
        out = cv2.multiply(self.frame, 1.0, scale=1.0 / _peak(self.frame), dtype=cv2.CV_32F)
        return cv2.pow(out, _GAMMA) if linear else out

    def detail(self, linear: bool) -> np.ndarray:
        if linear not in self._details:
            self._details[linear] = _detail(cv2.pow(cv2.max(self.light, 0), _GAMMA) if linear else self.light)
        return self._details[linear]

    def same_as(self, other: "_Seen") -> bool:
        """The same picture shown again."""
        return cv2.norm(self.soft, other.soft, cv2.NORM_INF) < 4 / 255


def measure(now: _Seen, other: _Seen, linear: bool = False) -> Share:
    """How much of ``other`` is in ``now``."""
    a, b = now.detail(linear), other.detail(linear)
    if min(a.shape[1:]) < 16:
        return Share()
    limit = (9 if linear else 14) / 255
    strength = np.abs(b)
    # What stands still is in both frames anyway, and says nothing.
    size = (17, 17)
    moves = cv2.blur(np.abs(a - b).sum(0), size) > 0.3 * cv2.blur(strength.sum(0), size)
    # Neither does an edge that only moved a little, as it is still next to where it was.
    around = np.ones((7, 7), np.uint8)
    gone = np.stack([cv2.max(cv2.dilate(p, around) * (q > 0), -cv2.erode(p, around) * (q < 0)) for p, q in zip(a, b)]) < 0.75 * strength
    at = np.flatnonzero((strength > limit) & moves & gone)
    weight = strength.ravel()[at]
    ratio = a.ravel()[at] / b.ravel()[at]
    inside = (ratio > _FROM) & (ratio < _TO)
    at, ratio, weight = at[inside], ratio[inside], np.minimum(weight[inside], 4 * limit) / (2 * limit)
    band = at % (a.shape[1] * a.shape[2]) // a.shape[2] * _BANDS // a.shape[1]
    votes = np.bincount(band * _BINS + ((ratio - _FROM) / _WIDTH).astype(np.int64), weight, _BANDS * _BINS)[:_BANDS * _BINS]
    return _most_common(votes.reshape(_BANDS, _BINS))


def _most_common(votes: np.ndarray) -> Share:
    if votes.sum() < 150:
        return Share()
    best = Share()
    for slope in _SLOPES:
        level = abs(slope) < 1e-6
        line = votes.sum(0) if level else sum(np.interp(_CENTERS + slope * height, _CENTERS, row, left=0, right=0)
                                              for height, row in zip(_HEIGHTS, votes))
        peak, around = np.convolve(line, _NARROW, "same"), np.convolve(line, _BROAD, "same")
        clear = (peak - around) / np.sqrt(around + 3) * (1 if level else 0.85)
        # What moves slowly is still partly there, more often the more it looks like before. That is a
        # rise towards 100%, and not an answer that stands alone.
        beyond = np.lib.stride_tricks.sliding_window_view(np.pad(peak, (0, 11), mode="edge"), 12)
        clear[(_CENTERS < -0.12) | (_CENTERS > 0.57) | (beyond.min(1) > 0.8 * peak) | (beyond[:, :4].max(1) > peak + 1e-6)] = 0
        top = int(clear.argmax())
        if clear[top] > best.clear:
            near = slice(max(0, top - 2), top + 3)
            weight = np.maximum(peak[near] - around[near], 0)
            best = Share(float((weight * _CENTERS[near]).sum() / (weight.sum() + 1e-9)), 0.0 if level else float(slope), float(clear[top]))
    return best


def unmix(frame: np.ndarray, other: np.ndarray, share: Share, linear: bool = False) -> np.ndarray:
    """``frame`` without its share of ``other``."""
    height = frame.shape[0]
    rows = np.clip(share.amount + share.slope * ((np.arange(height) + 0.5) / height - 0.5), 0, MOST).astype(np.float32)
    peak = _peak(frame)
    now, before = (cv2.multiply(f, 1.0, scale=1.0 / peak, dtype=cv2.CV_32F) for f in (frame, other))
    needed = _where_changed(now, before, 3 / 255)
    if linear:
        now, before = cv2.pow(now, _GAMMA), cv2.pow(before, _GAMMA)
    amount = needed * (rows / (1 - rows))[:, None]
    out = cv2.subtract(now, cv2.multiply(cv2.subtract(before, now), cv2.merge([amount] * 3)))
    if linear:
        out = cv2.pow(cv2.max(out, 0), 1 / _GAMMA)
    return _to_integer(cv2.multiply(out, peak), frame.dtype)


def _where_changed(a: np.ndarray, b: np.ndarray, least: float) -> np.ndarray:
    """1 where two pictures differ and 0 where they do not. There is only noise to make stronger there."""
    height, width = a.shape[:2]
    factor = min(1.0, WIDEST / width)
    gap = cv2.cvtColor(cv2.absdiff(cv2.GaussianBlur(a, (0, 0), 1 / factor), cv2.GaussianBlur(b, (0, 0), 1 / factor)), cv2.COLOR_RGB2GRAY)
    if factor < 1:
        gap = cv2.resize(gap, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    gap = cv2.GaussianBlur(gap, (0, 0), 2) ** 2
    needed = gap / (gap + least ** 2)
    return needed if factor == 1 else cv2.resize(needed, (width, height), interpolation=cv2.INTER_LINEAR)


def _put_together(frames: list[np.ndarray], factors: np.ndarray, own: int, linear: bool, like: np.ndarray) -> np.ndarray:
    """A film frame, as a sum of frames. ``factors`` are [row, frame], and ``own`` is the one it replaces."""
    height = like.shape[0]
    rows = (np.arange(height) + 0.5) / height * len(factors) - 0.5
    out = np.zeros_like(frames[own])
    for frame, column in zip(frames, factors.T):
        if frame is not None:
            weight = np.interp(rows, np.arange(len(factors)), column).astype(np.float32)
            out = cv2.accumulateProduct(frame, np.broadcast_to(weight[:, None, None], frame.shape).copy(), out)
    now, out = (cv2.pow(cv2.max(f, 0), 1 / _GAMMA) if linear else f for f in (frames[own], out))
    needed = _where_changed(out, now, 1.5 / 255)
    out = cv2.add(now, cv2.multiply(cv2.subtract(out, now), cv2.merge([needed] * 3)))
    return _to_integer(cv2.multiply(out, _peak(like)), like.dtype)


def portion(frames: list[np.ndarray], fps: float = 0) -> float:
    """How many of these frames, which follow each other, have ghosting. From 0 to 1."""
    remover = Ghosting(True, fps)
    try:
        for frame in frames:
            remover.push(frame)
        remover.flush()
    finally:
        remover.close()
    return sum(share.found for share in remover.shares) / max(1, len(remover.shares))


@dataclass
class _State:
    """What is known from earlier frames of the scene."""
    before: tuple[_Seen, _Seen] | None = None      # the last different frame, as it came and as it went out
    older: _Seen | None = None                     # the finished one before that
    last: tuple[_Seen, _Seen] | None = None
    first: _Seen | None = None                     # the first of the frames that show the same as the last one
    taken: tuple = ()                              # what was taken away from it
    trail: Share | None = None                     # what every frame has kept of the one before, for some time now
    steady: int = 0
    favours: list[float] = field(default_factory=lambda: [0.0, 0.0])     # mixing numbers, mixing light


class Ghosting:
    """Gives frames back in order, a few later than they were put in."""

    def __init__(self, on: bool, fps: float = 0):
        self.active = on
        self._finder = rhythm.Finder(fps)
        self._rhythm: rhythm.Rhythm | None = None
        self._smear: smear.Smear | None = None
        self._came: collections.deque = collections.deque()                 # the waiting frames as they came, each with the one before
        self._last: np.ndarray | None = None
        self._pushed = self._learned = self._stepped = 0
        self._past: collections.deque = collections.deque(maxlen=_NEAR)
        self._full: dict[int, tuple[bool, np.ndarray]] = {}                 # frames in the form they are added up in
        self.shares: collections.deque = collections.deque(maxlen=1000)     # what was taken away from each recent frame
        self._waiting: collections.deque = collections.deque()
        self._state = _State()
        self._pool = ThreadPoolExecutor(min(6, os.cpu_count() or 1)) if on else None

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        if not self.active:
            return [frame]
        self._came.append((frame, self._last))
        self._waiting.append(self._pool.submit(self._see, frame, self._last, self._smear))
        self._last = frame
        self._pushed += 1
        # At the start, gather enough to find a rhythm for the first frames too, if they are not huge.
        enough = min(rhythm.SPAN, int(1e9 / frame.nbytes)) if self._finder.active and not self._stepped else 0
        if len(self._waiting) <= max(REACH, enough - 1):
            return []
        return [self._step() for _ in range(len(self._waiting) - REACH)]

    def flush(self) -> list[np.ndarray]:
        return [self._step() for _ in range(len(self._waiting))]

    def close(self):
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _see(self, frame: np.ndarray, before: np.ndarray | None, smeared: smear.Smear | None) -> _Seen:
        small = self._finder.small(_light(frame)) if self._finder.active else None
        seen = _Seen(smeared.undo(frame, before) if smeared and before is not None else frame)
        seen.small = small
        return seen

    def _step(self) -> np.ndarray:
        number, now, came = self._stepped, self._waiting.popleft().result(), self._came.popleft()
        self._stepped += 1
        if self._finder.active:
            while self._learned < self._pushed:
                self._finder.push(self._learned, (now if self._learned == number else self._waiting[self._learned - number - 1].result()).small)
                self._learned += 1
            if number % 5 == 0:
                self._rhythm = self._finder.look()
                if self._smear != self._finder.smear:
                    self._smear = self._finder.smear
                    self._waiting = collections.deque(self._pool.submit(self._see, *pair, self._smear) for pair in self._came)
                    now, self._full = self._see(*came, self._smear), {}
        out = self._from_rhythm(number, now) if self._rhythm else None
        if out is None:
            out = self._alone(now)
        self._past.append(now)
        return out

    def _from_rhythm(self, number: int, now: _Seen) -> np.ndarray | None:
        """The film frame that this one mostly shows, or None if that is not known."""
        checked = self._finder.check(self._rhythm, number)
        if checked is None:
            return None
        found, steady = checked
        around = {number - i: seen for i, seen in enumerate(reversed(self._past), 1)}
        around |= {number + i: job.result() for i, job in enumerate(list(self._waiting)[:_NEAR], 1)} | {number: now}
        numbers = np.array([n for n in sorted(around) if n in steady])
        factors, ghost = rhythm.recipe(found, number, numbers, 64)
        self._state = _State(favours=self._state.favours)
        if ghost < 0.01:
            self.shares.append(Share())
            return now.frame
        self.shares.append(Share(ghost, 0.0, 99.0))
        used = [n for n, column in zip(numbers, factors.T) if np.abs(column).max() > 0.015 or n == number]
        self._full = {n: v for n, v in self._full.items() if n >= number - _NEAR and v[0] == found.linear}
        jobs = {n: self._pool.submit(around[n].full, found.linear) for n in used if n not in self._full}
        self._full |= {n: (found.linear, job.result()) for n, job in jobs.items()}
        factors = factors[:, np.isin(numbers, used)]
        return _put_together([self._full[n][1] for n in used], factors / factors.sum(1, keepdims=True), used.index(number), found.linear, now.frame)

    def _alone(self, now: _Seen) -> np.ndarray:
        """Without a rhythm, every frame is compared with its neighbours."""
        state = self._state
        if state.last and is_cut(state.last[0].layout, now.layout):
            state = self._state = _State(favours=state.favours)
        if state.first and now.same_as(state.first):     # many videos show frames more than once
            out, share = unmix(now.frame, *state.taken) if state.taken else now.frame, state.taken[1] if state.taken else Share()
            self.shares.append(share)
            state.last = now, now if out is now.frame else _Seen(out)
            return out
        if state.last:
            state.older, state.before = state.before and state.before[1], state.last
        state.first, state.taken = now, ()
        following, previous = None, now
        for waiting in list(self._waiting)[:2]:
            seen = waiting.result()
            if is_cut(previous.layout, seen.layout):
                break
            if not seen.same_as(now):
                following = seen
                break
            previous = seen
        out, share = self._clean(now, following)
        self.shares.append(share)
        state.last = now, now if out is now.frame else _Seen(out)
        return out

    def _clean(self, now: _Seen, following: _Seen | None) -> tuple[np.ndarray, Share]:
        state, linear = self._state, self._state.favours[1] > 1.4 * self._state.favours[0]
        jobs = {}
        if state.before:
            raw, clean = state.before
            jobs["raw"] = raw
            if clean is not raw:
                jobs["clean"] = clean
        if following:
            jobs["next"] = following
        running = {name: self._pool.submit(measure, now, other, linear) for name, other in jobs.items()}
        shares = {name: job.result() for name, job in running.items()}
        raw = shares.get("raw", Share())

        # Trails have the same strength all the time, so frames that say little can rely on the others.
        if raw.found and state.trail and abs(raw.amount - state.trail.amount) < 0.06:
            state.steady += 1
            state.trail = Share(state.trail.amount + (raw.amount - state.trail.amount) / min(state.steady + 1, 10), 0, raw.clear)
        elif raw.found:
            state.trail, state.steady = raw, 0
        elif raw.none or state.steady < 1:
            state.trail, state.steady = None, 0
        if state.trail and state.steady >= 1:
            return self._take(now, "raw", jobs["raw"], state.trail, linear)

        name = max((n for n in ("raw", "clean") if n in shares), key=lambda n: shares[n].clear, default=None)
        if name and "clean" in shares and all(shares[n].found for n in ("raw", "clean")) and state.older:
            # A trail holds all that was in the frame before. Two mixed frames hold a finished one.
            # The wrong choice leaves some of the frame before that, or takes too much of it away.
            left = {n: self._pool.submit(lambda n: measure(_Seen(unmix(now.frame, jobs[n].frame, shares[n], linear)), state.older, linear), n)
                    for n in ("raw", "clean")}
            left = {n: abs(s.amount) if (s := job.result()).clear > 4 else 0.0 for n, job in left.items()}
            if abs(left["raw"] - left["clean"]) > 0.02:
                name = min(left, key=left.get)
        choices = [n for n in (name, "next") if n in shares and shares[n].found]
        if not choices:
            return now.frame, Share()
        if len(choices) == 2 and max(shares[n].amount for n in choices) > 0.45:
            chosen = min(choices, key=lambda n: shares[n].amount)      # the picture is mostly the other one
        else:
            chosen = max(choices, key=lambda n: shares[n].clear)
        return self._take(now, chosen, jobs[chosen], shares[chosen], linear)

    def _take(self, now: _Seen, name: str, other: _Seen, share: Share, linear: bool) -> tuple[np.ndarray, Share]:
        # The right way of mixing gives the same share in bright and dark parts, which makes it clearer.
        favours = self._state.favours
        if share.clear > _CLEAR:
            rival = measure(now, other, not linear).clear
            for way, clear in ((linear, share.clear), (not linear, rival)):
                favours[way] = 0.95 * favours[way] + clear
        self._state.taken = other.frame, share, linear
        return unmix(now.frame, other.frame, share, linear), share
