"""Finds the scenes that a good video, such as a trailer, has in common with a recording.

A trailer has a hundred short shots in another order, with titles in between and other black bars,
and a recording can last for hours. So every shot is boiled down to a small pattern of what is
brighter and darker than its surroundings, which hardly depends on colors, contrast or size. The
patterns that are most alike are then compared closely (see match.py), and only those that show
the same picture for certain are used.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterator

import cv2
import numpy as np

from . import color, edit, ffmpeg, screen

SCENES = 10                 # enough different ones for a good match
TRIES = 45                  # places to compare closely before giving up
_PATTERN = 48, 27
_LOOKS = 6                  # per second, in the good video
_MOST = 160                 # pictures of the good video


@dataclass
class Shot:
    """A picture of the good video, and where it could be in the recording."""
    time: float
    pattern: np.ndarray
    score: float = 0.0
    place: float = 0.0


def pattern(grey: np.ndarray) -> np.ndarray | None:
    """What is brighter and darker than its surroundings. None if there is hardly anything to see."""
    small = cv2.GaussianBlur(cv2.resize(grey, _PATTERN, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 0.8)
    around = cv2.GaussianBlur(small, (0, 0), 6)
    spread = np.sqrt(np.maximum(cv2.GaussianBlur((small - around) ** 2, (0, 0), 6), 0))
    if np.percentile(spread, 60) < 1.5:
        return None
    out = ((small - around) / (spread + 2)).ravel()
    return out / np.linalg.norm(out)


def shots(good: ffmpeg.VideoInfo, on_progress: Callable[[float], None] = lambda _d: None) -> list[Shot]:
    """The clearest picture of every shot, or a few of them if it is long."""
    decoder = ffmpeg.Decoder(good, ffmpeg.Cleanup(), small_width=min(320, good.width))
    fps, every = float(good.fps), max(1, round(float(good.fps) / _LOOKS))
    out: list[Shot] = []
    best, clearest, began, before = None, 0.0, 0.0, None

    def finish():
        if best is not None:
            out.append(best)

    try:
        for number, frame in enumerate(decoder):
            if number % every:
                continue
            time = number / fps
            now = color.layout(frame)
            if before is not None and color.is_cut(before, now) or time - began > 2.5:
                finish()
                best, clearest, began = None, 0.0, time
            before = now
            grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            clear = float(cv2.Laplacian(grey, cv2.CV_32F).std())
            if clear > clearest and (seen := pattern(grey)) is not None:
                best, clearest = Shot(time, seen), clear
            on_progress(min(1.0, time / max(good.duration, 0.1)))
        finish()
    finally:
        decoder.close()
    return [out[i] for i in np.unique(np.linspace(0, len(out) - 1, min(_MOST, len(out))).astype(int))] if out else []


def _looks(info: ffmpeg.VideoInfo, corners: str, follow: bool, shape: str) -> Iterator[tuple[float, np.ndarray]]:
    """A small picture of the recording about every second, without the room around the screen."""
    marks = screen.Marks.parse(corners) if corners else None
    view = screen.flat_info(info, corners, shape)
    size = 320, max(16, round(320 * view.height / view.width))
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=min(480, info.width), rarely=ffmpeg.key_frames_every(info) <= 1.2)

    def flat(frame: np.ndarray) -> np.ndarray:
        frame = screen.flatten(frame, screen.spot(frame, marks, follow), size) if marks else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    try:
        with ThreadPoolExecutor(1) as pool:         # reading goes on meanwhile
            coming = None
            for number, frame in enumerate(decoder):
                if coming:
                    yield (number - 1) / decoder.RARELY, coming.result()
                coming = pool.submit(flat, frame)
            if coming:
                yield number / decoder.RARELY, coming.result()
    finally:
        decoder.close()


def candidates(info: ffmpeg.VideoInfo, found: list[Shot], good: ffmpeg.VideoInfo, corners: str = "", follow: bool = True, shape: str = "auto",
               on_progress: Callable[[float], None] = lambda _d: None) -> list[Shot]:
    """Where each shot could be, with the likeliest first. A shot can appear more than once."""
    times, patterns, view = [], [], screen.flat_info(info, corners, shape)
    # Black bars of the recording may be black, grey, or cut off. So both possibilities are tried.
    wide = (good.display_width / good.display_height) / (view.display_width / view.display_height)
    for time, grey in _looks(info, corners, follow, shape):
        height, width = grey.shape
        inner = grey
        if wide > 1.05:
            cut = round(height * (1 - 1 / wide) / 2)
            inner = grey[cut:height - cut]
        elif wide < 0.95:
            cut = round(width * (1 - wide) / 2)
            inner = grey[:, cut:width - cut]
        for part in [grey] if inner is grey else [grey, inner]:
            if (seen := pattern(np.ascontiguousarray(part))) is not None:
                times.append(time)
                patterns.append(seen)
        on_progress(min(1.0, time / max(info.duration, 0.1)))
    if not times or not found:
        return []
    times = np.array(times)
    alike = np.stack([s.pattern for s in found]) @ np.stack(patterns).T
    usual = np.median(alike, axis=1), alike.std(axis=1) + 1e-3
    out = []
    for shot, scores, middle, spread in zip(found, alike, *usual):
        scores = scores.copy()
        for _ in range(2):
            at = int(scores.argmax())
            if scores[at] < 0.3:
                break
            # What looks like many other scenes proves little.
            out.append(Shot(shot.time, shot.pattern, float(scores[at]) + 0.02 * float((scores[at] - middle) / spread), float(times[at])))
            scores[np.abs(times - times[at]) < 3] = -1
    return sorted(out, key=lambda s: -s.score)


def without_bars(good: ffmpeg.VideoInfo) -> ffmpeg.VideoInfo:
    return ffmpeg.framed(good, 0, edit.find_bars(good))


def picture(good: ffmpeg.VideoInfo, time: float) -> np.ndarray | None:
    decoder = ffmpeg.Decoder(good, ffmpeg.Cleanup(), start=max(0.0, time - 0.25 / float(good.fps)), duration=2 / float(good.fps))
    try:
        return next(iter(decoder), None)
    finally:
        decoder.close()
