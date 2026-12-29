"""Cutting parts out, giving scenes their own settings, and joining videos.

A result can be made of several parts. Each is a stretch of one video with its own settings, and
is made like a video of its own. The pipeline then joins the finished parts.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import subprocess
from pathlib import Path
from typing import Callable, NamedTuple

import cv2
import numpy as np

from . import audio, color, ffmpeg, soundtrack

# Settings that may differ between scenes. The others belong to the whole result.
PER_SCENE = ("model", "ai_denoise", "original", "faces", "deblock", "ghosting", "dust", "scratches", "denoise", "flicker", "auto_color", "blacks",
             "reds", "brightness", "contrast", "saturation", "warmth", "match", "match_strength", "room_light", "edges", "sharpen", "grain", "stabilize")
MOST = 2000


class Clip(NamedTuple):
    info: "ffmpeg.VideoInfo | str"
    settings: "pipeline.Settings"      # noqa: F821


def check(settings) -> str:
    """Bring ``settings.parts`` into its usual form, or raise a ``SettingsError``.

    It is a JSON list of ``[start, end, {setting: value}]``, in seconds and in the order they appear.
    """
    from .pipeline import SettingsError

    try:
        parts = [(float(start), float(end), dict(changes)) for start, end, changes in json.loads(settings.parts)]
    except (ValueError, TypeError):
        raise SettingsError("The list of parts could not be read") from None
    if not parts:
        raise SettingsError("Every part is left out, so there is nothing to export.")
    if len(parts) > MOST:
        raise SettingsError(f"There are more than {MOST} parts. Remove some of the splits.")
    base = {**dataclasses.asdict(settings), "parts": ""}
    for start, end, changes in parts:
        if not 0 <= start < end < float("inf"):
            raise SettingsError("Every part must end after it starts")
        if wrong := set(changes) - set(PER_SCENE):
            raise SettingsError(f"This cannot differ between scenes: {', '.join(sorted(wrong))}")
        if changes:
            type(settings).parse(base | changes)
    return json.dumps([[round(start, 6), round(end, 6), dict(sorted(changes.items()))] for start, end, changes in parts], separators=(",", ":"))


def expand(clips: list[Clip]) -> list[Clip]:
    """One entry for every stretch that is made in one go."""
    out: list[Clip] = []
    for info, settings in clips:
        if not settings.parts:
            out.append(Clip(info, settings))
            continue
        base, last = dataclasses.replace(settings, parts=""), None
        for start, end, changes in json.loads(settings.parts):
            if info.duration:
                if start >= info.duration - 0.5 / float(info.fps):
                    continue
                end = 0.0 if end >= info.duration - 0.5 / float(info.fps) else end
            if last == (start, changes):      # goes on as before, so there is no reason to stop here
                out[-1] = Clip(info, dataclasses.replace(out[-1].settings, end=end))
            else:
                out.append(Clip(info, dataclasses.replace(base, **changes, start=start, end=end)))
            last = end, changes
    if not out:
        from .pipeline import SettingsError
        raise SettingsError("The selection starts after the end of the video")
    return out


def at(settings, position: float):
    """The settings for the scene at ``position``, without the parts."""
    changes = next((c for start, end, c in json.loads(settings.parts or "[]") if start <= position < end), {})
    return dataclasses.replace(settings, parts="", **changes)


def identity(clips: list[Clip]) -> dict:
    """What must be the same for an unfinished result to be carried on with."""
    def source(info) -> list:
        about = os.stat(info.path)
        return [str(info.path), about.st_size, about.st_mtime_ns]

    chosen = [{k: v for k, v in dataclasses.asdict(c.settings).items() if k not in ("device", "tile")} for c in clips]
    out = {"source": source(clips[0].info), "settings": chosen[0]}
    if len(clips) > 1:
        out["clips"] = [[source(c.info), s] for c, s in zip(clips[1:], chosen[1:])]
    return out


# --- Sound ------------------------------------------------------------------------------------

_FADE = audio.RATE // 200      # 5 ms, which prevents a click at each join


def join_sound(parts: list[tuple], folder: Path, message: Callable[[str], None], stop: Callable[[], bool]) -> list[Path]:
    """Write the sound of (info, settings, start, seconds) one after the other, as ``sound-N.flac``.

    There are as many tracks as the video with the most of them has. The others are silent in between.
    """
    tracks = max(len(info.audio) for info, *_ in parts)
    done = []
    for track in range(tracks):
        ready, new = folder / f"sound-{track}.flac", folder / f"sound-{track}.new"
        done.append(ready)
        if ready.exists():
            continue
        sources = _swapped(parts, folder, message, stop) if track == 0 else {}
        parts_now = [(sources[info.path, settings.sound][0], settings, start - sources[info.path, settings.sound][1], seconds)
                     if (info.path, settings.sound) in sources else (info, settings, start, seconds) for info, settings, start, seconds in parts]
        repaired: dict = {}      # each video is only repaired once, from its first part to its last
        for info, settings, start, seconds in parts_now:
            repair = audio.Repair(settings.hiss, settings.hum, settings.level, settings.echo)
            if repair.active and track < len(info.audio):
                a, b, _ = repaired.get((info.path, repair), (start, start + seconds, 0))
                repaired[info.path, repair] = min(a, start), max(b, start + seconds), len(repaired)
        files = {}
        for (path, repair), (a, b, number) in repaired.items():
            info = next(i for i, *_ in parts_now if i.path == path)
            files[path, repair] = a, audio.clean(info, track, repair, folder / f"sound-{1000 * (track + 1) + number}.new", start=a, duration=b - a,
                                                 progress=lambda p: message(f"Cleaning audio, {int(p * 100)}%"), stop=stop)
        channels = max(audio._channels(info, track) for info in {i.path: i for i, *_ in parts_now if track < len(i.audio)}.values())
        raw = ["-ar", str(audio.RATE), "-ac", str(channels), "-f", "f32le"]
        writer = ffmpeg._Process(["-y", *raw, "-i", "-", "-sample_fmt", "s32", "-c:a", "flac", "-compression_level", "2", "-f", "flac", str(new)],
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
        try:
            position, written = 0.0, 0
            for number, (info, settings, start, seconds) in enumerate(parts_now):
                message(f"Preparing sound, {100 * number // len(parts)}%")
                position += seconds
                count = round(position * audio.RATE) - written       # rounding must not add up
                written += count
                source, stream = info.path, track
                key = info.path, audio.Repair(settings.hiss, settings.hum, settings.level, settings.echo)
                if key in files:
                    (first, source), stream = files[key], 0
                    start -= first
                _copy(writer, None if track >= len(info.audio) else source, stream, start, count, channels, raw, stop)
            writer.process.stdin.close()
            if writer.process.wait():
                raise ffmpeg.FFmpegError(f"Could not join the sound: {writer.error()}")
        finally:
            writer.kill()
            for file in [file for _first, file in files.values()] + [Path(info.path) for info, _first in sources.values()]:
                file.unlink(missing_ok=True)
        new.replace(ready)
    return done


def _swapped(parts: list[tuple], folder: Path, message: Callable[[str], None], stop: Callable[[], bool]) -> dict:
    """The new sound of the videos that get one, from their first part to their last, as {(path, sound): (info, start)}."""
    spans: dict = {}
    for info, settings, start, seconds in parts:
        if settings.sound and info.audio:
            a, b, _ = spans.get((info.path, settings.sound), (start, start + seconds, info))
            spans[info.path, settings.sound] = min(a, start), max(b, start + seconds), info
    return {key: (soundtrack.write(info, soundtrack.Soundtrack.parse(key[1]), folder / f"sound-{900 + number}.new", start=a, duration=b - a,
                                   progress=lambda p: message(f"Swapping the sound, {int(p * 100)}%"), stop=stop), a)
            for number, (key, (a, b, info)) in enumerate(spans.items())}


def _copy(writer, source, stream: int, start: float, count: int, channels: int, raw: list[str], stop: Callable[[], bool]):
    """Send exactly ``count`` samples, with silence where there is no sound."""
    done = 0
    if source:
        reader = ffmpeg._Process([*(["-ss", f"{start:.6f}"] if start > 0 else []), "-t", f"{count / audio.RATE + 0.1:.6f}", "-i", str(source),
                                  "-map", f"0:a:{stream}", "-af", f"aresample={audio.RATE}:async=1:first_pts=0", *raw, "-"],
                                 stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        try:
            while done < count and (chunk := audio._exactly(reader.process.stdout, min(count - done, audio.RATE * 4) * channels * 4)):
                if stop():
                    raise InterruptedError
                block = np.frombuffer(chunk[:len(chunk) // (4 * channels) * 4 * channels], "<f4").reshape(-1, channels)
                place = np.arange(done, done + len(block))
                fade = np.clip(np.minimum(place + 1, count - place) / _FADE, 0, 1).astype(np.float32)
                audio._write(writer, block * fade[:, None])
                done += len(block)
                if len(chunk) % (4 * channels):
                    break
        finally:
            reader.kill()
    while done < count:
        size = min(count - done, audio.RATE * 4)
        audio._write(writer, np.zeros((size, channels), np.float32))
        done += size


# --- Looking at a video -------------------------------------------------------------------------

def find_cuts(info: ffmpeg.VideoInfo, on_progress: Callable[[float], None] = lambda _p: None, shortest: float = 0.4) -> list[float]:
    """When each new scene starts, in seconds."""
    decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), small_width=min(160, info.width))
    fps, cuts, before, latest = float(info.fps), [], None, 0.0
    try:
        for number, frame in enumerate(decoder):
            now = color.layout(frame)
            if before is not None and number / fps - latest >= shortest and color.is_cut(before, now):
                latest = number / fps
                cuts.append(round(latest, 6))
            before = now
            if number % 20 == 0:
                on_progress(min(1.0, number / fps / max(info.duration, 0.1)))
    finally:
        decoder.close()
    return cuts


def find_bars(info: ffmpeg.VideoInfo) -> str:
    """What to keep so that black bars at the edges are gone, as in ``Settings.crop``. Empty if there are none."""
    brightest = None
    for position in np.linspace(0.04, 0.96, 16):
        decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), start=info.duration * position, duration=2 / float(info.fps), grey_width=info.width)
        try:
            for frame in itertools.islice(decoder, 1):
                # Thin bright specks are noise, or the head-switching lines at the bottom of tape.
                calm = cv2.medianBlur(frame, 3)
                brightest = calm if brightest is None else np.maximum(brightest, calm)
        finally:
            decoder.close()
    if brightest is None or np.percentile(brightest, 99) < 40:       # nothing but darkness to go by
        return ""
    edges = []
    for lines in (brightest, brightest.T):
        lit = np.flatnonzero((lines > 28).mean(axis=1) > 0.02)
        size = len(lines)
        first, last = (int(lit[0]), int(lit[-1]) + 1) if len(lit) else (0, size)
        # The line next to a bar is a mix of both, so it goes as well.
        edges.append((first + 2 if first else 0, last - 2 if last < size else size, size))
    (top, bottom, height), (left, right, width) = edges
    if right - left < width * 0.3 or bottom - top < height * 0.3 or (left < 3 and top < 3 and width - right < 3 and height - bottom < 3):
        return ""
    return ",".join(f"{v:.5f}" for v in (left / width, top / height, right / width, bottom / height))
