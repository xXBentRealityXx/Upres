"""The processing pipeline: decode, clean, correct color, upscale, finish, retime, encode.

Each stage has its own thread joined by short queues, so the disk, CPU, GPU and video
encoder all work at once and memory use stays bounded however long the video is.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import itertools
import math
import queue
import re
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import audio, deinterlace, edit, engine, faces, ffmpeg, film, ghosting, hdr, models, match, motion, oncard, screen, screenlight, soundtrack, stabilize, trailer, unfinished
from .analyze import detect_interlacing
from .color import ColorGrade, is_cut, layout
from .temporal import FlickerReducer, Grain, TemporalDenoiser, blend, resize, sharpen

MAX_SIDE = 16384


PIECE_SECONDS = 120      # how much work a crash or power cut can undo


class Cancelled(Exception):
    pass


class Paused(Exception):
    """The export stopped, and carries on when it is processed again."""


class SettingsError(ValueError):
    pass


_STANDARD = "only works on standard video. This video is HDR. Convert it to standard color first, under HDR."


@dataclass(frozen=True)
class Settings:
    model: str = "general"       # a key of models.MODELS, or "none"
    size: str = "2x"             # "2x"-style factor or "2160p"-style height
    ai_denoise: float = 0.5      # General model only
    original: float = 0.0        # how much of the un-enhanced picture to mix back
    faces: float = 0.0           # how much of each rebuilt face to use
    turn: int = 0                # degrees clockwise: 0, 90, 180 or 270
    crop: str = ""               # what to keep: left, top, right, bottom from 0 to 1, after turning; empty for all
    deinterlace: str = "auto"    # auto, off, on, double, telecine
    ai_deinterlace: bool = False # rebuild missing lines with a network
    deblock: float = 0.0
    ghosting: bool = False       # take away what is left of neighbouring frames
    dust: float = 0.0            # dust, hairs and dropouts on film and tape
    scratches: float = 0.0       # upright scratches on film
    denoise: float = 0.0
    flicker: float = 0.4
    auto_color: float = 0.0      # measured correction of faded blacks, faded reds and tints
    blacks: float = 0.0          # pull the darkest parts of the picture down to true black
    reds: float = 0.0            # strengthen red hues only
    brightness: float = 0.0      # this and the next three run from -1 to 1
    contrast: float = 0.0
    saturation: float = 0.0
    warmth: float = 0.0
    sharpen: float = 0.0
    grain: float = 0.0
    stabilize: float = 0.0
    fps: str = "source"          # "source", a multiple such as "2x", or a rate such as "60"
    slow: int = 1                # 2, 4 or 8 times slower
    hiss: float = 0.0
    hum: bool = False
    level: float = 0.0           # evens out quiet and loud passages
    echo: float = 0.0            # reduces the sound of the room
    sound: str = ""              # a better recording to use instead, see soundtrack.Soundtrack
    corners: str = ""            # where a filmed screen is, see screen.Marks; empty for normal video
    shape: str = "auto"          # proportions of that screen: auto, 16:9, 2.39:1, ...
    follow: bool = True          # keep the filmed screen still when the camera moves
    banding: float = 0.0         # evens out flicker and rolling bands
    screen_color: float = 0.0    # takes away the light around a filmed screen, and its tint
    room_light: float = 0.0      # -1 to 1, how much more or less of that light to take away than was measured
    edges: float = 0.0           # -1 to 1, brighter or darker edges, in stops
    match_strength: float = 1.0
    match: str = ""              # colors measured from a good picture, see match.Match
    codec: str = "h265"
    quality: str = "high"
    depth: str = "auto"          # auto, 8, 10
    hdr: str = "off"             # the brightest highlights in nits, see hdr.PEAKS, for standard video, or "standard" to end HDR
    hardware: bool = True
    device: str = "auto"
    tile: int = 0
    start: float = 0.0
    end: float = 0.0             # 0 means to the end
    parts: str = ""              # what to keep instead of all from start to end, with changed settings, see edit.Part

    @classmethod
    def parse(cls, data: dict) -> "Settings":
        """Build settings from untrusted input, rejecting anything out of range."""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        if unknown := set(data) - set(fields):
            raise SettingsError(f"Unknown setting: {', '.join(sorted(unknown))}")
        values = {}
        for key, value in data.items():
            kind = type(fields[key].default)
            try:
                if kind is bool and not isinstance(value, bool):
                    raise ValueError
                values[key] = kind(value)
            except (TypeError, ValueError):
                raise SettingsError(f"Invalid value for {key}: {value!r}") from None
        result = cls(**values)
        choices = {"model": {*models.available(), "none"}, "codec": set(ffmpeg.CODECS), "quality": set(ffmpeg.QUALITIES),
                   "depth": {"auto", "8", "10"}, "deinterlace": {"auto", "off", "on", "double", "telecine"},
                   "slow": {1, 2, 4, 8}, "turn": {0, 90, 180, 270}, "hdr": {"off", "standard", *hdr.PEAKS}, "shape": {"auto", *screen.SHAPES}, "fps": {"source", "2x", "4x", "24", "25", "30", "50", "60", "120"},
                   "device": {"auto", *(d["id"] for d in engine.available_devices())}}
        for key, allowed in choices.items():
            if getattr(result, key) not in allowed:
                raise SettingsError(f"{key} must be one of: {', '.join(map(str, sorted(allowed)))}")
        for key in ("ai_denoise", "original", "deblock", "dust", "scratches", "denoise", "flicker", "sharpen", "grain",
                    "auto_color", "blacks", "reds", "faces", "stabilize", "hiss", "level",
                    "echo", "banding", "screen_color", "match_strength"):
            if not 0 <= getattr(result, key) <= 1:
                raise SettingsError(f"{key} must be between 0 and 1")
        for key in ("brightness", "contrast", "saturation", "warmth", "room_light", "edges"):
            if not -1 <= getattr(result, key) <= 1:
                raise SettingsError(f"{key} must be between -1 and 1")
        if result.match:
            try:
                match.Match.parse(result.match)
            except match.MatchError as e:
                raise SettingsError(str(e)) from None
        if result.sound:
            try:
                soundtrack.Soundtrack.parse(result.sound)
            except soundtrack.SoundError as e:
                raise SettingsError(str(e)) from None
        if not re.fullmatch(r"\d+(\.\d+)?x|\d+p", result.size):
            raise SettingsError("size must look like 2x or 2160p")
        if not (0 <= result.start < float("inf") and 0 <= result.end < float("inf")):
            raise SettingsError("start and end must be positive times")
        if result.corners:
            try:
                screen.Marks.parse(result.corners)
            except ValueError as e:
                raise SettingsError(str(e)) from None
            if result.stabilize > 0 and result.follow:
                raise SettingsError("Stabilize cannot be combined with following a filmed screen, which already "
                                    "holds the picture still.")
        if result.end and result.end <= result.start:
            raise SettingsError("The end of the selection must come after its start")
        if result.crop:
            try:
                left, top, right, bottom = (float(v) for v in result.crop.split(","))
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError
            except ValueError:
                raise SettingsError("crop must be left,top,right,bottom as parts of the picture, such as 0,0.12,1,0.88") from None
        if result.parts:
            result = dataclasses.replace(result, start=0.0, end=0.0, parts=edit.check(result))
        return result


def _color_grade(settings: Settings, fps: float = 25, card=None) -> ColorGrade:
    return ColorGrade(auto=settings.auto_color, blacks=settings.blacks, reds=settings.reds,
                      brightness=settings.brightness, contrast=settings.contrast,
                      saturation=settings.saturation, warmth=settings.warmth, fps=fps, card=card)


@dataclass(frozen=True)
class Plan:
    """Decisions derived from the settings and one particular source."""
    width: int
    height: int
    fps: Fraction           # of the frames being worked on
    output_fps: Fraction
    net_scale: int
    work_bits: int
    output_bits: int
    cleanup: ffmpeg.Cleanup
    canvas: tuple[int, int]      # size of the result, larger than the picture if it needs black bars
    draws: bool                  # whether missing frames are drawn; otherwise the nearest one is repeated
    colors: ffmpeg.VideoInfo     # the video whose kind of colors the result has


def opened(info: ffmpeg.VideoInfo, settings: Settings) -> ffmpeg.VideoInfo:
    """The video as it is read: turned, cropped, and in standard colors if the settings ask for them."""
    return ffmpeg.framed(info, settings.turn, settings.crop, settings.hdr == "standard")


def seen(info: ffmpeg.VideoInfo, settings: Settings) -> ffmpeg.VideoInfo:
    """The video as most steps see it: a filmed screen already fills the picture."""
    return screen.flat_info(info, settings.corners, settings.shape)


def output_size(info: ffmpeg.VideoInfo, settings: Settings) -> tuple[int, int]:
    info, size = seen(opened(info, settings), settings), settings.size
    width, height = info.display_width, info.display_height
    if size.endswith("x"):
        factor = float(size[:-1])
    else:
        # Fit in the 16:9 frame of that name, turned on its side for portrait video.
        # "2160p" therefore makes a wide-screen film 3840 pixels across.
        short = int(size[:-1])
        long = short * 16 / 9
        factor = min(long / max(width, height), short / min(width, height))
    out = tuple(max(2, 2 * round(v * factor / 2)) for v in (width, height))
    if max(out) > MAX_SIDE:
        raise SettingsError(f"{out[0]} x {out[1]} is too large. The limit is {MAX_SIDE} pixels per side.")
    return out


@dataclass(frozen=True)
class Shared:
    """What all parts of one result have in common."""
    canvas: tuple[int, int]
    fps: Fraction
    bits: int
    colors: ffmpeg.VideoInfo


def make_plan(info: ffmpeg.VideoInfo, settings: Settings, shared: Shared | None = None) -> Plan:
    if shared:   # as large as fits
        shown = seen(info, settings)
        factor = min(shared.canvas[0] / shown.display_width, shared.canvas[1] / shown.display_height)
        width, height = (min(limit, max(2, 2 * round(v * factor / 2))) for v, limit in zip((shown.display_width, shown.display_height), shared.canvas))
    else:
        width, height = output_size(info, settings)
    mode, top_first = settings.deinterlace, True
    if mode != "off":
        detected, top_first = detect_interlacing(ffmpeg.plain(info))
        if mode == "auto":
            mode = detected
    cleanup = ffmpeg.Cleanup(mode, top_first, settings.deblock, settings.ai_deinterlace and mode in ("on", "double"))
    net_scale = 1
    if settings.model != "none":
        source = seen(info, settings)
        needed = max(width / source.width, height / source.height)
        options = [s for s in (1, 2, 4) if models.find(settings.model).scale % s == 0]
        net_scale = next((s for s in options if s >= needed * 0.99), options[-1])
    if settings.hdr in hdr.PEAKS:
        if info.hdr:
            raise SettingsError("This video is HDR already. Turn off the conversion to HDR.")
        if settings.codec == "h264":
            raise SettingsError("H.264 cannot hold HDR video. Choose H.265 or another format.")
    if settings.codec == "prores" or settings.hdr in hdr.PEAKS:
        output_bits = 10
    elif settings.depth != "auto":
        output_bits = int(settings.depth)
    else:
        # 10-bit H.264 plays almost nowhere, so it is only used when asked for.
        output_bits = 10 if info.bits > 8 and settings.codec != "h264" else 8
    if shared:
        output_bits = shared.bits
    grading = _color_grade(settings).active
    if grading and info.hdr:
        raise SettingsError(f"Color correction {_STANDARD}")
    if settings.banding > 0 and info.hdr:
        raise SettingsError(f"Removing flicker and bands {_STANDARD}")
    work_bits = 16 if info.bits > 8 or output_bits > 8 or grading or settings.banding > 0 or settings.screen_color > 0 or settings.match or settings.edges else 8
    if settings.edges and info.hdr:
        raise SettingsError(f"Changing the edges {_STANDARD}")
    if settings.match and info.hdr:
        raise SettingsError(f"Matching a good picture {_STANDARD}")
    if settings.screen_color > 0 and info.hdr:
        raise SettingsError(f"Restoring the colors of a filmed screen {_STANDARD}")
    if settings.faces > 0 and info.hdr:
        raise SettingsError(f"Face restoration {_STANDARD}")
    fps = cleanup.fps(info.fps)
    output_fps = shared.fps if shared else motion.target_rate(fps, settings.fps)
    if output_fps > 240:
        raise SettingsError(f"{float(output_fps):g} frames per second is too many. The limit is 240.")
    return Plan(width, height, fps, output_fps, net_scale, work_bits, output_bits, cleanup,
                shared.canvas if shared else (width, height), settings.fps != "source" or settings.slow > 1,
                shared.colors if shared else info)


class _Finisher:
    """Turns a cleaned source frame and its AI version into the final picture."""

    def __init__(self, settings: Settings, width: int, height: int, face_network: faces.FaceNetwork | None,
                 card=None, watch: "Stopwatch | None" = None):
        self.settings, self.width, self.height = settings, width, height
        self.faces = faces.FaceRestorer(settings.faces, face_network)
        invents = settings.model != "none" or self.faces.strength > 0
        self.flicker = FlickerReducer(settings.flicker if invents else 0, card)
        self._watch = watch or Stopwatch()
        self._layout = None

    def __call__(self, source: np.ndarray, enhanced: np.ndarray | None) -> np.ndarray:
        if enhanced is None:
            frame = resize(source, self.width, self.height)
        else:
            frame = resize(enhanced, self.width, self.height)
            if self.settings.original > 0:
                frame = blend(frame, resize(source, self.width, self.height), self.settings.original)
        if self.faces.strength > 0:
            now = layout(source)
            with self._watch.step("Faces"):
                frame = self.faces(source, frame, self._layout is None or is_cut(self._layout, now))
            self._layout = now
        with self._watch.step("Flicker reduction"):
            frame = self.flicker(source, frame)
        return sharpen(frame, self.settings.sharpen)


@dataclass
class _Networks:
    upscaler: object | None = None
    faces: faces.FaceNetwork | None = None
    interpolator: motion.Interpolator | None = None


def _load(settings: Settings, plan: Plan, progress, *, moving: bool = True) -> _Networks:
    out = _Networks()
    if settings.model != "none":
        out.upscaler = engine.get_upscaler(
            settings.model, scale=plan.net_scale, denoise=settings.ai_denoise, bits=plan.work_bits,
            device=settings.device, tile=settings.tile, progress=progress)
    if settings.faces > 0:
        out.faces = faces.get_network(settings.device, progress)
    if plan.cleanup.ai:
        deinterlace.get_network(settings.device, progress)
    if moving and plan.draws and plan.output_fps * settings.slow > plan.fps:
        out.interpolator = motion.get_interpolator(plan.work_bits, settings.device, progress)
    return out


def _corrections(info: ffmpeg.VideoInfo, plan: Plan, strength: float, start: float, duration: float | None,
                 message: Callable[[str], None], halted: Callable[[], bool]) -> stabilize.Stabilizer:
    """Watch the selection once at low resolution to learn how the camera moves."""
    total = max(1, round((duration if duration is not None else info.duration - start) * plan.fps))
    untouched = dataclasses.replace(plan.cleanup, deblock=0, ai=False)
    decoder = ffmpeg.Decoder(info, untouched, start=start, duration=duration,
                             grey_width=min(stabilize.WIDTH, info.width))

    def report(count: int):
        if halted():
            raise Cancelled
        if count % 10 == 0:
            message(f"Measuring camera shake, {min(99, count * 100 // total)}%")

    try:
        return stabilize.Stabilizer.measure(decoder, float(plan.fps), strength, report)
    finally:
        decoder.close()


def _watch_screen(info: ffmpeg.VideoInfo, plan: Plan, settings: Settings, start: float, duration: float | None,
                  message: Callable[[str], None], halted: Callable[[], bool]) -> screen.Correction | None:
    """Work out how to straighten each frame and even out its light, watching the selection once if needed."""
    if not settings.corners and settings.banding <= 0:
        return None
    frames = decoder = None
    if settings.banding > 0 or settings.follow:
        untouched = dataclasses.replace(plan.cleanup, deblock=0, ai=False)
        decoder = ffmpeg.Decoder(info, untouched, start=start, duration=duration,
                                 small_width=min(screen.WIDTH, info.width))
        frames = decoder
    total = max(1, round((duration if duration is not None else info.duration - start) * plan.fps))

    def report(count: int):
        if halted():
            raise Cancelled
        if count % 10 == 0:
            message(f"Watching the screen, {min(99, count * 100 // total)}%")

    try:
        return screen.measure(info, frames or (), float(plan.fps), corners=settings.corners, shape=settings.shape,
                              follow=settings.follow, banding=settings.banding, on_frame=report)
    finally:
        if decoder:
            decoder.close()


def _measure_light(info: ffmpeg.VideoInfo, settings: Settings, message: Callable[[str], None],
                   halted: Callable[[], bool]) -> screenlight.Light | None:
    """What is wrong with the colors of a filmed screen, judged by the whole video and not only by the selection."""
    def report(done: float):
        if halted():
            raise Cancelled
        message(f"Measuring the light, {int(100 * done)}%")

    return screen.light(info, settings.corners, settings.follow, report)


_MATCH_AROUND = 4.0         # seconds before and after, where a good picture is looked for


def match_picture(info: ffmpeg.VideoInfo, settings: Settings, picture: np.ndarray, time_: float,
                  message: Callable[[str], None] = lambda _m: None, halted: Callable[[], bool] = lambda: False,
                  reach: float = _MATCH_AROUND, quick: bool = False) -> tuple[list[tuple], float]:
    """Find a good picture in the video near ``time_``. Returns colors to compare, for ``match.fit``, and the time of that frame.

    With ``quick``, small copies of the frames have to do for finding the best one.
    """
    shown = opened(info, settings)
    if shown.hdr:
        raise SettingsError(f"Matching a good picture {_STANDARD}")
    plan = make_plan(shown, dataclasses.replace(settings, match=""))
    fps, finder = float(plan.fps), match.Finder(picture)
    seeker, tries, enough = (match.Finder(picture, 640), 1, match.FEWEST // 2) if quick else (finder, 2, match.FEWEST)
    marks, view = screen.Marks.parse(settings.corners) if settings.corners else None, screen.flat_info(shown, settings.corners, settings.shape)
    size = (640, max(2, round(640 * view.height / view.width))) if quick else (view.width, view.height)
    around = round(reach * fps)

    def frames(first: int, last: int, step: int):
        """Frames by their number in the video."""
        first = max(0, first)
        decoder = ffmpeg.Decoder(shown, ffmpeg.Cleanup(plan.cleanup.deinterlace), start=max(0.0, (first - 0.25) / fps), duration=(last - first + 2) / fps)
        try:
            for number, frame in zip(range(first, last + 1), decoder):
                if halted():
                    raise Cancelled
                if (number - first) % step == 0:
                    yield number, screen.flatten(frame, screen.spot(frame, marks, settings.follow), size) if marks else frame
        finally:
            decoder.close()

    def fits(first: int, last: int, step: int):
        """How many details fit in each of those frames, its number, and where the picture lies in it."""
        coming = frames(first, last, step)
        with ThreadPoolExecutor(4) as pool:
            while group := list(itertools.islice(coming, 8)):
                for (number, _frame), (count, matrix) in zip(group, pool.map(lambda f: seeker.place(f[1]), group)):
                    yield count, number, matrix

    message("Looking for this moment")
    middle, step, found = int(time_ * fps + 0.01), max(1, round(fps / 5)), []
    for count, number, _matrix in fits(middle - around, middle + around, step):
        message(f"Looking for this moment, {min(99, max(0, 100 * (number - middle + around) // (2 * around)))}%")
        found.append((count, number))
    if quick and max(found, default=(0, 0))[0] < enough:
        raise SettingsError("This picture was not found here.")
    # Things that move are sharp in few frames, so look at all of them around the best places.
    message("Looking more closely")
    close = {}
    for _count, near in sorted(found, reverse=True)[:tries + 1]:
        close |= {number: (count, number, matrix) for count, number, matrix in fits(near - step, near + step, 1)}
    best = sorted((c for c in close.values() if c[2] is not None), key=lambda c: -c[0])[:tries]
    if not best or best[0][0] < enough:
        raise SettingsError("This picture was not found here. Go to the same moment in the video first. "
                            "If you are there already, try a picture that shows more detail.")
    # Compare the frame as it is just before its colors are adjusted. The camera often mixes frames, so its neighbours may fit better.
    plain = dataclasses.replace(settings, model="none", size="1x", ai_denoise=0.0, faces=0.0, sharpen=0.0, grain=0.0, hdr="standard", match="", edges=0.0,
                                auto_color=0.0, blacks=0.0, reds=0.0, brightness=0.0, contrast=0.0, saturation=0.0, warmth=0.0)
    results = []
    for count, number, matrix in best:
        if halted():
            raise Cancelled
        _before, frame = preview_frame(info, (number + 0.5) / fps, plain, message)
        fitting, exact = finder.place(frame)
        if quick:
            if fitting < match.FEWEST:
                continue
            resized = np.diag([finder.width / seeker.width] * 2 + [1.0])
            matrix = resized @ matrix @ np.linalg.inv(resized)
        # Repaired frames may show fewer details, but these are where they were.
        for place in (matrix, exact):
            if place is not None and len((pairs := finder.pairs(frame, place))[0]) > 200:
                results.append((match.likeness(*pairs[:2]), number, pairs))
    likeness, number, pairs = max(results, key=lambda r: r[0], default=(0.0, 0, None))
    if likeness < match.ALIKE:
        raise SettingsError("This picture shows too little of the same scene. Try another one.")
    return [pairs], (number + 0.5) / fps


def match_video(info: ffmpeg.VideoInfo, settings: Settings, path: str, message: Callable[[str], None] = lambda _m: None,
                halted: Callable[[], bool] = lambda: False) -> tuple[list[tuple], list[float]]:
    """Find the scenes that a good video, such as a trailer, shares with this one. Returns the same as ``match_picture``, for each scene."""
    shown = opened(info, settings)
    if shown.hdr:
        raise SettingsError(f"Matching a trailer {_STANDARD}")
    good = ffmpeg.framed(ffmpeg.probe(path), standard=True)

    def share(text: str):
        def tell(done: float):
            if halted():
                raise Cancelled
            message(f"{text}, {min(99, int(100 * done))}%")
        return tell

    message("Reading the trailer")
    good = trailer.without_bars(good)
    shots = trailer.shots(good, share("Reading the trailer"))
    places = trailer.candidates(shown, shots, good, settings.corners, settings.follow, settings.shape, share("Searching the whole video"))
    found: list[tuple[float, float, tuple]] = []
    for number, shot in enumerate(places[:trailer.TRIES]):
        if len(found) == trailer.SCENES:
            break
        if any(abs(shot.time - time_) < 0.01 or abs(shot.place - place) < 3 for time_, place, _pairs in found):
            continue        # known already
        text = f"Comparing scenes, {len(found)} found" + (f", {round(100 * number / min(len(places), trailer.TRIES))}%" if number else "")
        message(text)
        picture = trailer.picture(good, shot.time)
        if picture is None:
            continue
        try:
            pairs, place = match_picture(info, settings, picture, shot.place, lambda _m, text=text: message(text), halted, reach=1.6, quick=True)
        except SettingsError:
            continue
        found.append((shot.time, place, pairs[0]))
    if not found:
        raise SettingsError("No scene of this trailer was found in the video. Try another trailer or a clip, or match a single picture.")
    kept = {id(p) for p in match.agreeing([pairs for _time, _place, pairs in found])}
    found = [f for f in found if id(f[2]) in kept]
    # A few thousand places say as much as all of them.
    return [tuple(part[::max(1, len(pairs[0]) // 3000)] for part in pairs) for _time, _place, pairs in found], [place for _time, place, _pairs in found]


# --- Whole videos ---------------------------------------------------------------

@dataclass
class Progress:
    message: str = ""
    done: int = 0
    total: int = 0
    fps: float = 0.0
    eta: float | None = None
    steps: list[tuple[str, float]] = dataclasses.field(default_factory=list)    # see Stopwatch.steps


def describe(steps: list[tuple[str, float]]) -> str:
    return "Time per frame, slowest step first: " + ", ".join(f"{name} {1000 * seconds:.0f} ms" for name, seconds in steps if seconds > 0.0005)


_END = object()


class Stopwatch:
    """Measures how long each step works on a frame. All steps work at once and wait for the slowest one, which does not count."""

    def __init__(self):
        self._spent: dict[tuple[int, str], float] = {}
        self._now = threading.local()

    def _switch(self, name: str | None) -> str | None:
        now, before = time.monotonic(), getattr(self._now, "name", None)
        if before:
            key = threading.get_ident(), before
            self._spent[key] = self._spent.get(key, 0.0) + now - self._now.since
        self._now.name, self._now.since = name, now
        return before

    @contextlib.contextmanager
    def step(self, name: str | None):
        """What is done inside belongs to this step, and to none of those around it. None is for waiting."""
        before = self._switch(name)
        try:
            yield
        finally:
            self._switch(before)

    def steps(self, frames: int) -> list[tuple[str, float]]:
        """The seconds per frame of each step, with those first that hold the others up."""
        spent = dict(self._spent)
        threads: dict[int, float] = {}
        for (thread, _name), seconds in spent.items():
            threads[thread] = threads.get(thread, 0.0) + seconds
        order = sorted(spent, key=lambda key: (-threads[key[0]], -spent[key]))
        return [(name, spent[thread, name] / max(1, frames)) for thread, name in order]


class _Runner:
    """A set of threads that stop together when any of them fails or the job is cancelled."""

    def __init__(self, cancelled: Callable[[], bool]):
        self.stop = threading.Event()
        self.cancelled = cancelled
        self.error: BaseException | None = None
        self.threads: list[threading.Thread] = []
        self.watch = Stopwatch()

    def halted(self) -> bool:
        return self.stop.is_set() or self.cancelled()

    def put(self, q: queue.Queue, item):
        with self.watch.step(None):
            while True:
                if self.halted():
                    raise Cancelled
                try:
                    return q.put(item, timeout=0.1)
                except queue.Full:
                    pass

    def items(self, q: queue.Queue):
        while True:
            if self.halted():
                raise Cancelled
            try:
                with self.watch.step(None):
                    item = q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is _END:
                return
            yield item

    def start(self, work: Callable[[], None], name: str):
        def guarded():
            try:
                with self.watch.step(name):
                    work()
            except Cancelled:
                self.stop.set()
            except BaseException as e:
                self.error = self.error or e
                self.stop.set()

        thread = threading.Thread(target=guarded, daemon=True)
        thread.start()
        self.threads.append(thread)

    def join(self):
        for thread in self.threads:
            thread.join()


def _untouched(cleanup: ffmpeg.Cleanup) -> ffmpeg.Cleanup:
    """Only the parts of cleanup that change the frame rate, so frames still pair up."""
    mode = cleanup.deinterlace
    return ffmpeg.Cleanup(mode if mode in ("double", "telecine") else "off", cleanup.top_first)


def _fit(picture: np.ndarray, plan: Plan, width: int = 0, height: int = 0) -> np.ndarray:
    """Add black bars where the picture has other proportions than the result."""
    if plan.canvas == (plan.width, plan.height):
        return picture
    if width:   # an untouched picture, which may have any size
        picture = resize(picture, width, height)
    left, top = ((full - size) // 2 for full, size in zip(plan.canvas, (picture.shape[1], picture.shape[0])))
    return cv2.copyMakeBorder(picture, top, plan.canvas[1] - picture.shape[0] - top, left, plan.canvas[0] - picture.shape[1] - left, cv2.BORDER_CONSTANT)


def _original(surface, index: int, original: np.ndarray | None, cleaned: np.ndarray) -> np.ndarray:
    if original is None:   # the second decoder ended early
        return cleaned
    return surface.flat(index, original) if surface else original


def process(source: str | ffmpeg.VideoInfo | list[edit.Clip], target: str | Path, settings: Settings | None = None, *,
            on_progress: Callable[[Progress], None] | None = None,
            on_frame: Callable[[np.ndarray, Callable[[], np.ndarray], float], None] | None = None,
            cancel: threading.Event | None = None, pause: threading.Event | None = None, compare: str = "") -> Path:
    """Process a video file, or several ``Clip``s, which are joined into one result.

    What is done so far is kept in a folder next to ``target``. An export that was stopped with
    ``pause``, by an error or by a crash carries on from there when it is started again with the
    same settings. ``cancel`` deletes it.

    ``on_frame`` gets every finished picture, a function that returns the untouched picture it
    was made from, and its time in the first video, or -1 when it is from another one. It must
    return quickly, because the export waits.

    With ``compare`` the result is a silent clip with the untouched picture stacked above
    the processed one, which lets a viewer show both in perfect sync. It is "h264", which plays
    everywhere, or "ffv1", which keeps every color.
    """
    clips = source if isinstance(source, list) else [edit.Clip(source, settings)]
    clips = [edit.Clip(c.info if isinstance(c.info, ffmpeg.VideoInfo) else ffmpeg.probe(c.info), c.settings) for c in clips]
    clips = [edit.Clip(opened(c.info, c.settings), c.settings) for c in clips]
    target = Path(target)
    for info, chosen in clips:
        if target.exists() and target.samefile(info.path):
            raise SettingsError("The output would overwrite the original video. Choose another name.")
        if info.duration and chosen.start >= info.duration:
            raise SettingsError("The selection starts after the end of the video")
    target.parent.mkdir(parents=True, exist_ok=True)

    status = Progress("Analyzing")
    report = on_progress or (lambda _p: None)

    def message(text: str):
        status.message = text
        report(status)

    message("Analyzing")
    cancel, pause = cancel or threading.Event(), pause or threading.Event()
    halted = lambda: cancel.is_set() or pause.is_set()  # noqa: E731
    folder, defaults = unfinished.folder_for(target), dataclasses.asdict(Settings())
    parts = edit.expand(clips)
    work = None
    try:
        if len(parts) > 1:
            work = unfinished.Unfinished(folder, edit.identity(clips), defaults)
            return _process_parts(clips, parts, target, work, defaults, status, message, report, on_frame, cancel, halted)
        info, settings = parts[0]
        plan = make_plan(info, settings)
        end = min(settings.end or info.duration, info.duration or settings.end)
        trimmed = settings.start > 0 or bool(settings.end)
        duration = end - settings.start if trimmed else None
        status.total = max(1, round((end - settings.start) * settings.slow * plan.output_fps))
        message("Loading model")
        if not compare:
            work = unfinished.Unfinished(folder, unfinished.identity(info, clips[0].settings, plan), defaults)
            status.done = work.frames
        if not work:
            return _process(info, target, settings, plan, None, status, message, report, on_frame, cancel, halted, duration, compare=compare)
        if not work.state["complete"]:
            _repair_sound(info, settings, work.folder, settings.start, duration, message, halted)
            _process(info, target, settings, plan, work, status, message, report, on_frame, cancel, halted, duration)
        return _save(info, target, settings, plan, work, work.pieces, status, message, halted, start=settings.start, duration=duration)
    except Cancelled:
        if pause.is_set() and not cancel.is_set():
            raise Paused from None
        if work:
            work.clear()
        raise
    except BaseException:
        if work and not unfinished.finished_frames(work.folder):
            work.clear()
        raise


def _process_parts(clips: list[edit.Clip], parts: list[edit.Clip], target: Path, work: unfinished.Unfinished, defaults: dict,
                   status: Progress, message, report, on_frame, cancel: threading.Event, halted) -> Path:
    """Make each part as a video of its own, all alike, and join them."""
    first, settings = parts[0]
    if len({info.hdr for info, _ in parts}) > 1:
        raise SettingsError("HDR and standard videos cannot be joined, unless HDR is converted to standard color.")
    leading = make_plan(first, settings)
    shared = Shared(leading.canvas, leading.output_fps, max(make_plan(info, chosen).output_bits for info, chosen in clips), first)
    plans = [make_plan(info, chosen, shared) for info, chosen in parts]
    # Whole frames of the source, so that neighbours neither repeat nor miss one.
    ranges = []
    for (info, chosen), plan in zip(parts, plans):
        last = max(1, round(info.duration * plan.fps))
        start = min(round(chosen.start * plan.fps), last - 1)
        ranges.append((start, max(start + 1, min(last, round(chosen.end * plan.fps)) if chosen.end else last)))
    lengths = [(end - start) / plan.fps for (start, end), plan in zip(ranges, plans)]   # in seconds
    ends = [round(sum(lengths[:i + 1]) * settings.slow * shared.fps) for i in range(len(parts))]
    counts = [max(0, end - start) for start, end in zip([0, *ends], ends)]
    status.total = sum(counts)

    # Without anything left out or joined, the sound can stay as it is.
    whole = all(a[0].path == b[0].path and x[1] == y[0] and p.fps == q.fps
                for a, b, x, y, p, q in zip(parts, parts[1:], ranges, ranges[1:], plans, plans[1:]))
    start, duration = float(ranges[0][0] / plans[0].fps), float(sum(lengths))
    if whole:
        _repair_sound(first, settings, work.folder, start, duration, message, halted)
    else:
        message("Preparing sound")
        try:
            edit.join_sound([(info, chosen, float(begin / plan.fps), float(length)) for (info, chosen), (begin, _), length, plan
                             in zip(parts, ranges, lengths, plans)], work.folder, message, halted)
        except InterruptedError:
            raise Cancelled from None

    # Parts by different encoders would not fit together.
    pieces, before, encoder = [], 0, work.state["encoder"] if unfinished.finished_frames(work.folder) else ""
    for number, ((info, chosen), plan, (begin, end), length, count) in enumerate(zip(parts, plans, ranges, lengths, counts), 1):
        if halted():
            raise Cancelled
        if not count:
            continue
        # A quarter of a frame early, so that rounding cannot skip or repeat one.
        chosen = dataclasses.replace(chosen, start=float((begin - Fraction(1, 4)) / plan.fps) if begin else 0.0, end=0.0)
        own = unfinished.Unfinished(work.folder / f"part-{number:04}", {**unfinished.identity(info, chosen, plan), "frames": count}, defaults)
        if not own.pieces:
            own.note(encoder=encoder)
        part = Progress("Loading model", own.frames, count)

        def tell(_p=None, part=part, number=number, before=before):
            status.done, status.fps, status.steps = before + part.done, part.fps, part.steps
            status.eta = (status.total - status.done) / part.fps if part.fps else None
            status.message = part.message if part.message == "Processing" else f"Part {number} of {len(parts)}: {part.message}"
            report(status)

        def say(text: str, part=part, tell=tell):
            part.message = text
            tell()

        if not own.state["complete"]:
            same = info.path == first.path
            show = on_frame and (on_frame if same else lambda picture, original, _time: on_frame(picture, original, -1.0))
            _process(info, target, chosen, plan, own, part, say, tell, show, cancel, halted, float(length), frames=count)
        encoder = own.state["encoder"]
        if work.state["encoder"] != encoder:
            work.note(encoder=encoder)
        pieces += own.pieces
        before += count
    return _save(first, target, settings, plans[0], work, pieces, status, message, halted, start=start if whole else 0.0,
                 duration=duration if whole else None, edited=not whole)


def _repair_sound(info: ffmpeg.VideoInfo, settings: Settings, folder: Path, start: float, duration: float | None, message, halted):
    repair = audio.Repair(settings.hiss, settings.hum, settings.level, settings.echo)
    if not repair.active and not settings.sound:
        return
    for i in range(len(info.audio)):
        ready, new, swapped = folder / f"sound-{i}.flac", folder / f"sound-{i}.new", folder / f"sound-{900 + i}.new"
        if ready.exists():
            continue
        source, stream, begin = info, i, start
        try:
            if settings.sound and i == 0:
                source, stream, begin = soundtrack.write(info, soundtrack.Soundtrack.parse(settings.sound), swapped if repair.active else new, start=start,
                                                         duration=duration, progress=lambda p: message(f"Swapping the sound, {int(p * 100)}%"), stop=halted), 0, 0.0
            if repair.active or source is info:
                audio.clean(source, stream, repair, new, start=begin, duration=duration,
                            progress=lambda p: message(f"Cleaning audio, {int(p * 100)}%"), stop=halted)
        except InterruptedError:
            raise Cancelled from None
        finally:
            swapped.unlink(missing_ok=True)
        new.replace(ready)


def _process(info: ffmpeg.VideoInfo, target: Path, settings: Settings, plan: Plan, work: unfinished.Unfinished | None,
             status: Progress, message, report, on_frame, cancel: threading.Event, halted, duration: float | None, frames: int | None = None, compare: str = "") -> Path:
    """Make the pictures, as finished pieces in ``work``, or to ``compare`` in ``target``.

    With ``frames`` the result has exactly that many.
    """
    if halted():
        raise Cancelled
    keep = work.remember if work else lambda _name, make, _load, _save: make()
    finished_before = status.done
    step = plan.fps / (plan.output_fps * settings.slow)
    # Steps that remember earlier frames need some of them again to pick up where they were.
    lead = 12 + (ghosting.CONTEXT if settings.ghosting else 0) + (15 if settings.model != "none" and models.find(settings.model).temporal else 0)

    def entry(done: int) -> int:
        """The source frame to start from when that many frames of the result are finished."""
        return max(0, int(done * step) - lead) if done else 0

    first = entry(finished_before)
    networks = _load(settings, plan, message)
    if halted():
        raise Cancelled
    stabilizer = None
    if settings.stabilize > 0:
        stabilizer = keep("camera", lambda: _corrections(
            info, plan, settings.stabilize, settings.start, duration, message, halted), stabilize.Stabilizer.load, stabilize.Stabilizer.save)
    surface = None
    if settings.corners or settings.banding > 0:
        surface = keep("screen", lambda: _watch_screen(
            info, plan, settings, settings.start, duration, message, halted), screen.Correction.load, screen.Correction.save)
    light = None
    if settings.screen_color > 0:
        light = keep("light", lambda: _measure_light(info, settings, message, halted),
                     lambda data: screenlight.Light.load(data["light"]) if data["light"].size else None,
                     lambda made: {"light": made.save() if made else np.zeros(0)})
    relight = screenlight.Restorer(light, settings.screen_color, settings.room_light)
    matched, edges = match.Matcher(settings.match, settings.match_strength), screenlight.Edges(settings.edges)
    width, height = plan.canvas
    limit = (4096, 2048) if compare == "h264" else (3840, 2160)
    if compare and (width > limit[0] or height > limit[1]):  # hardware H.264 decoders stop at 4096 px
        factor = min(limit[0] / width, limit[1] / height)
        width, height = (2 * int(v * factor / 2) for v in (width, height))

    decoder = raw = encoder = denoiser = repairer = unmixer = None
    written = 0                     # frames in the piece being encoded
    runner = _Runner(halted)
    closer = ThreadPoolExecutor(1)  # finishes pieces while the next one is already being written
    closing: list[Future] = []
    try:
        window = {"bits": plan.work_bits, "start": settings.start, "duration": duration, "first": first}
        decoder = deinterlace.decode(info, plan.cleanup, device=settings.device, **window)
        # Untouched frames on their way to be shown beside the finished ones. A second decoder is
        # only needed when the first one already cleans.
        paired, untouched = compare or on_frame is not None, _untouched(plan.cleanup)
        originals: collections.deque = collections.deque()
        if paired and untouched != plan.cleanup:
            raw = ffmpeg.Decoder(info, untouched, **window)
        codec = ffmpeg.CODECS[compare or settings.codec]
        hardware = settings.hardware and not (settings.codec == "h264" and max(plan.canvas) > 4096)
        chosen = work.state["encoder"] if work and work.state["encoder"] and (work.pieces or frames) else ffmpeg.choose_encoder(codec, hardware)
        if work:
            work.note(encoder=chosen, total=status.total)   # pieces by different encoders would not fit together

        numbers = itertools.count(len(work.pieces) if work else 0)

        def begin() -> ffmpeg.Encoder:
            path = work.folder / f"piece-{next(numbers):05}.{ffmpeg.piece_extension(codec.id)}" if work else target
            return ffmpeg.Encoder(path, plan.colors, width=width, height=height * 2 if compare else height, fps=plan.output_fps,
                                  input_bits=plan.work_bits, output_bits=8 if compare == "h264" else 10 if compare else plan.output_bits,
                                  codec=codec.id, quality=settings.quality, encoder=chosen,
                                  hdr_peak=0 if compare else hdr.PEAKS.get(settings.hdr, 0))

        def close(piece: ffmpeg.Encoder, frames: int, grade_state):
            piece.finish()
            if any(f.done() and f.exception() for f in closing):
                return   # an earlier one is missing, so this one cannot be used
            if work:
                work.add(piece.target, frames, grade_state)

        encoder = begin()
        watch, on_card = runner.watch, not compare     # clips to look at are too short for finding out what is faster
        denoiser = TemporalDenoiser(settings.denoise, oncard.Denoise(settings.device) if settings.denoise > 0 and on_card else None)
        unmixer = ghosting.Ghosting(settings.ghosting, float(plan.fps))
        repairer = film.FilmRepair(settings.dust, settings.scratches)
        finisher = _Finisher(settings, plan.width, plan.height, networks.faces,
                             oncard.Flicker(settings.device) if settings.flicker > 0 and on_card else None, watch)
        grain = Grain(settings.grain, plan.width, plan.height)
        retimer = motion.Retimer(step, networks.interpolator, first)
        grade = _color_grade(settings, float(plan.fps), oncard.Color(settings.device) if plan.work_bits == 16 and on_card else None)
        if first and work.state["grade"]:
            grade.state = work.state["grade"]
        grades: collections.OrderedDict = collections.OrderedDict()   # its state before each recent frame

        def grade_at(done: int):
            state = grades.get(entry(done))
            return state and [None if v is None else np.asarray(v).tolist() for v in state]

        came, unmixed, cleaned, graded, enhanced, completed, finished = (queue.Queue(maxsize=3) for _ in range(7))

        def read():
            for index, frame in enumerate(decoder, first):
                if paired and not raw:
                    originals.append(frame)
                if surface:
                    with watch.step("Screen correction"):
                        frame = surface(index, frame)
                runner.put(came, frame)
            runner.put(came, _END)

        def unmix():
            for frame in runner.items(came):
                for ready in unmixer.push(frame):
                    runner.put(unmixed, ready)
            for ready in unmixer.flush():
                runner.put(unmixed, ready)
            runner.put(unmixed, _END)

        def repair():
            def denoise(frames):
                for frame in frames:
                    with watch.step("Noise reduction"):
                        done = denoiser.push(frame)
                    for ready in done:
                        runner.put(cleaned, ready)

            for frame in runner.items(unmixed):
                denoise(repairer.push(frame))
            denoise(repairer.flush())
            for ready in denoiser.flush():
                runner.put(cleaned, ready)
            runner.put(cleaned, _END)

        def correct():
            previous = output = None
            for index, frame in enumerate(runner.items(cleaned), first):
                if grade.active and work:
                    grades[index] = grade.state
                    if len(grades) > 1000:   # far more than there are frames on their way
                        grades.popitem(last=False)
                # Animation repeats frames a lot. Repeats skip both this step and the network.
                repeated = previous is not None and np.array_equal(frame, previous)
                if not repeated:
                    with watch.step("Screen color"):
                        lit = edges(matched(relight(frame)))
                    previous, output = frame, grade(lit)
                runner.put(graded, (output, repeated))
            runner.put(graded, _END)

        def enhance():
            if networks.upscaler is None:
                for frame, _repeated in runner.items(graded):
                    runner.put(enhanced, (frame, None))
                runner.put(enhanced, _END)
                return
            stream, waiting, result = networks.upscaler.stream(), collections.deque(), None

            def deliver(results):
                """Pair results with their frames. A repeated frame shares the result before it."""
                nonlocal result
                for made in results:
                    result = made
                    runner.put(enhanced, (waiting.popleft()[0], result))
                    while waiting and waiting[0][1]:
                        runner.put(enhanced, (waiting.popleft()[0], result))

            for frame, repeated in runner.items(graded):
                if repeated and not waiting:
                    runner.put(enhanced, (frame, result))
                    continue
                waiting.append((frame, repeated))
                if not repeated:
                    deliver(stream.push(frame))
            deliver(stream.flush())
            runner.put(enhanced, _END)

        def finish():
            raw_frames = iter(raw) if raw else None
            for index, (frame, result) in enumerate(runner.items(enhanced), first):
                picture = finisher(frame, result)
                before = None
                if paired:
                    original = next(raw_frames, None) if raw_frames else originals.popleft()
                    # Straightening waits until someone looks.
                    before = functools.partial(_original, surface, index, original, frame)
                if stabilizer:
                    # Motion between frames is measured on the source, so it has to move too.
                    frame, picture = stabilizer(index, frame), stabilizer(index, picture)
                runner.put(completed, (frame, picture, before))
            runner.put(completed, _END)

        def retime():
            number, latest = math.ceil(first / step), None

            def deliver(pictures):
                nonlocal number, latest
                for picture, before in pictures:
                    latest = picture, before
                    if number == frames:
                        return
                    number += 1
                    if number <= finished_before:   # only made to get going again
                        continue
                    picture = _fit(grain(picture, number - 1), plan)
                    if before and plan.canvas != (plan.width, plan.height):
                        before = functools.partial(lambda make: _fit(make(), plan, plan.width, plan.height), before)
                    if compare:
                        picture = np.vstack([resize(before(), width, height), resize(picture, width, height)])
                    runner.put(finished, (picture, before))

            for frame, picture, before in runner.items(completed):
                deliver(retimer.push(frame, picture, before))
            deliver(retimer.flush())
            while frames and latest and number < frames:   # the video ends a little earlier than it says
                deliver([latest])
            runner.put(finished, _END)

        def write_all():
            nonlocal encoder, written
            began = last_report = piece_began = time.monotonic()
            recent = [(began, status.done)]
            for picture, before in runner.items(finished):
                if work and written and time.monotonic() - piece_began > PIECE_SECONDS:
                    for done in [f for f in closing if f.done()]:
                        done.result()   # raises what went wrong
                    piece_began, following = time.monotonic(), begin()
                    closing.append(closer.submit(close, encoder, written, grade_at(status.done)))
                    encoder, written = following, 0
                encoder.write(picture)
                written += 1
                if on_frame:
                    with watch.step("Live view"):
                        on_frame(picture, before, settings.start + status.done / float(plan.output_fps * settings.slow))
                status.done += 1
                now = time.monotonic()
                if now - last_report >= 0.25:
                    last_report = now
                    recent = [r for r in recent if now - r[0] < 20][-80:] or recent[-1:]
                    status.fps = (status.done - recent[0][1]) / max(now - recent[0][0], 1e-6)
                    recent.append((now, status.done))
                    status.total = max(status.total, status.done)
                    status.eta = (status.total - status.done) / status.fps if status.fps else None
                    status.steps = watch.steps(status.done - finished_before)
                    status.message = "Processing"
                    report(status)
        def encode():
            nonlocal encoder
            try:
                write_all()
            finally:
                # Right away, because the other steps may need a while to stop.
                problem = sys.exc_info()[1]
                if work and written and not cancel.is_set() and (problem is None or isinstance(problem, Cancelled)):
                    encoder, last = None, encoder
                    closing.append(closer.submit(close, last, written, grade_at(status.done)))

        for part, name in ((read, "Reading"), (unmix, "Remove ghosting"), (repair, "Dust and scratches"), (correct, "Color"), (enhance, "AI model"),
                           (finish, "Finishing"), (retime, "Frame rate and grain"), (encode, "Saving")):
            runner.start(part, name)
        runner.join()
        for done in closing:
            done.result()
        if runner.error:
            raise runner.error
        if runner.halted():
            raise Cancelled
        if not status.done:
            raise ffmpeg.FFmpegError("No frames could be read from this part of the video.")
        if work:
            if encoder:   # it was stopped just before the end, and nothing was left to do
                encoder.abort()
                encoder = None
            work.note(complete=True)
            return target
        encoder.finish()
        encoder = None
        status.total, status.eta = status.done, 0
        message("Done")
        return target
    finally:
        runner.stop.set()
        closer.shutdown(wait=True)
        for part in (decoder, raw):
            if part:
                part.close()
        if encoder:
            encoder.abort()
        for step_ in (unmixer, repairer, denoiser):
            if step_:
                step_.close()


def _save(info: ffmpeg.VideoInfo, target: Path, settings: Settings, plan: Plan, work: unfinished.Unfinished, pieces: list[tuple[Path, int]],
          status: Progress, message, halted, *, start: float, duration: float | None, edited: bool = False) -> Path:
    """Put the finished pieces together, with sound."""
    status.done = status.total = sum(frames for _path, frames in pieces)
    status.eta = 0
    message("Saving")
    size, free = sum(path.stat().st_size for path, _ in pieces), shutil.disk_usage(work.folder).free
    if free < size * 1.05:
        raise ffmpeg.FFmpegError(f"The disk is too full to save the video. Free up {(size * 1.05 - free) / 1e9 + 0.1:.1f} GB, then try "
                                 "again. Nothing has to be processed again.")
    result = work.folder / f"finished{target.suffix.lower()}"
    sound = sorted(work.folder.glob("sound-*.flac"), key=lambda p: int(p.stem.split("-")[1]))
    if not ffmpeg.assemble(result, work.folder, pieces, info, fps=plan.output_fps, codec=settings.codec, start=start, duration=duration,
                           sound=sound, slow=settings.slow, edited=edited, stop=halted):
        raise Cancelled
    result.replace(target)
    work.clear()
    message("Done")
    return target


# --- Single-frame preview -------------------------------------------------------

def preview_frame(info: ffmpeg.VideoInfo, time_: float, settings: Settings,
                  progress: Callable[[str], None] | None = None, timing: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Process one frame, with enough neighbours for the temporal filters to work.

    Returns (untouched source frame, processed frame), and puts the frames per second of the AI
    model alone in ``timing``. Flicker reduction has no effect on
    a single frame, so it is not represented here.
    """
    info = opened(info, settings)
    plan = make_plan(info, settings)
    networks = _load(settings, plan, progress, moving=False)
    fps = float(plan.fps)
    denoiser = TemporalDenoiser(settings.denoise)
    stream = networks.upscaler.stream() if networks.upscaler else None
    unmixer = ghosting.Ghosting(settings.ghosting, float(plan.fps))
    repairer = film.FilmRepair(settings.dust, settings.scratches)
    context = denoiser.radius + (ghosting.CONTEXT if unmixer.active else 0) + (film.REACH if repairer.active else 0) + (stream.context if stream else 0) \
        + (2 if plan.cleanup.ai else 1 if plan.cleanup.deinterlace in ("on", "double") else 0)
    if plan.cleanup.deinterlace == "telecine":
        context += 5
    wanted = min(max(0, int(time_ * fps + 0.01)), max(0, round(info.duration * fps) - 1))
    first = max(0, wanted - context)
    # Aim just before the frame so rounding cannot skip past it.
    start = max(0.0, (first - 0.25) / fps) if first else 0.0
    count = wanted - first + context + 1

    def frames(cleanup):
        decoder = deinterlace.decode(info, cleanup, device=settings.device, bits=plan.work_bits, start=start, duration=(count + 1) / fps)
        try:
            return [f for f, _ in zip(decoder, range(count))]
        finally:
            decoder.close()

    untouched = _untouched(plan.cleanup)
    before = frames(untouched)
    source = before if plan.cleanup == untouched else frames(plan.cleanup)
    if not source or not before:
        raise ffmpeg.FFmpegError("No frame could be read at this position.")
    # Watch a little more than that, to see how the light flickers and to find the screen.
    lead = min(first, round(fps))
    begin = max(0.0, (first - lead - 0.25) / fps) if first > lead else 0.0
    surface = _watch_screen(info, plan, settings, begin, (lead + count + fps / 2) / fps,
                            progress or (lambda _m: None), lambda: False)
    if surface:
        source = [surface(lead + i, f) for i, f in enumerate(source)]
        before = [surface.flat(lead + i, f) for i, f in enumerate(before)]
    index = min(wanted - first, len(source) - 1)
    try:
        source = [out for f in source for out in unmixer.push(f)] + unmixer.flush()
        repaired = [out for f in source for out in repairer.push(f)] + repairer.flush()
        cleaned = [out for f in repaired for out in denoiser.push(f)] + denoiser.flush()
    finally:
        unmixer.close()
        repairer.close()
        denoiser.close()
    # Frames either side are needed only as far as the network looks.
    around = cleaned[max(0, index - stream.context):index + stream.context + 1] if stream else [cleaned[index]]
    position = min(index, stream.context) if stream else 0
    if settings.screen_color > 0:
        relight = screenlight.Restorer(_measure_light(info, settings, progress or (lambda _m: None), lambda: False), settings.screen_color, settings.room_light)
        around = [relight(f) for f in around]
    matched, edges = match.Matcher(settings.match, settings.match_strength), screenlight.Edges(settings.edges)
    around = [edges(matched(f)) for f in around]
    grade = _color_grade(settings)
    if len(around) > 1:
        measured = grade(around[position])   # settle on this frame's correction first
        around = [measured if i == position else grade(f) for i, f in enumerate(around)]
    else:
        around = [grade(around[0])]
    frame, enhanced = around[position], None
    if stream:
        began, opening = time.perf_counter(), engine.opening_seconds
        enhanced = ([out for f in around for out in stream.push(f)] + stream.flush())[position]
        if timing is not None:
            if len(around) == 1:   # once more, because the first run is slower
                began, opening = time.perf_counter(), engine.opening_seconds
                stream.push(frame)
            timing["fps"] = len(around) / (time.perf_counter() - began - (engine.opening_seconds - opening))
    result = _Finisher(settings, plan.width, plan.height, networks.faces)(frame, enhanced)
    if settings.stabilize > 0:
        lead = min(wanted, round(1.5 * fps))
        begin = max(0.0, (wanted - lead - 0.25) / fps) if wanted > lead else 0.0
        steady = _corrections(info, plan, settings.stabilize, begin, 3.0, progress or (lambda _m: None), lambda: False)
        result = steady(lead, result)
    result = Grain(settings.grain, plan.width, plan.height)(result)
    return before[min(index, len(before) - 1)], result


def encode_hdr_png(frame: np.ndarray, info: ffmpeg.VideoInfo, peak: int = hdr.PAPER) -> bytes:
    """A picture that HDR screens show with their full brightness. ``peak`` is for ordinary video."""
    if not info.hdr:
        light = frame.astype(np.float32) / (255 if frame.dtype == np.uint8 else 65535)
        with ThreadPoolExecutor(8) as pool:
            rows = pool.map(lambda part: np.round(hdr.convert(part, peak) * 65535).astype(np.uint16), np.array_split(light, 16))
            frame = np.concatenate(list(rows))
    elif frame.dtype == np.uint8:
        frame = frame.astype(np.uint16) * 257
    ok, data = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Could not encode the preview image")
    return hdr.label_png(data.tobytes(), hybrid=info.color_transfer == "arib-std-b67")


def encode_png(frame: np.ndarray, max_width: int = 0) -> bytes:
    if frame.dtype != np.uint8:
        frame = cv2.convertScaleAbs(frame, alpha=1 / 257)
    if max_width and frame.shape[1] > max_width:
        frame = resize(frame, max_width, round(frame.shape[0] * max_width / frame.shape[1]))
    ok, data = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Could not encode the preview image")
    return data.tobytes()


def encode_jpeg(frame: np.ndarray, max_width: int, quality: int = 92) -> bytes:
    if frame.shape[1] > max_width:
        frame = resize(frame, max_width, max(1, round(frame.shape[0] * max_width / frame.shape[1])))
    if frame.dtype != np.uint8:
        frame = cv2.convertScaleAbs(frame, alpha=1 / 257)
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the picture")
    return data.tobytes()


def default_target(source: str | Path, settings: Settings, folder: str | Path | None = None, joined: bool = False) -> Path:
    """A descriptive output path that does not collide with an existing file."""
    source = Path(source)
    folder = Path(folder) if folder else source.parent
    extension = ffmpeg.CODECS[settings.codec].extension
    label = ("joined_" if joined else "") + ("clean" if settings.size == "1x" else settings.size)
    if settings.slow > 1:
        label += f"_slow{settings.slow}x"
    if settings.hdr in hdr.PEAKS:
        label += "_hdr"
    candidate, number = folder / f"{source.stem}_{label}.{extension}", 2
    while candidate.exists() or (part := unfinished.folder_for(candidate)).exists() and not unfinished.is_from(part, source, settings):
        candidate = folder / f"{source.stem}_{label}_{number}.{extension}"
        number += 1
    return candidate
