"""Swaps the sound of a video for a better recording of the same sound.

A phone that films a screen also records the room. If the film's own sound is at hand, or another
recorder ran at the same time, that file is lined up with the video by itself: first by the moments
where notes and syllables begin, which survive echo and noise, and then by the waves themselves, to a
thousandth of a second. Two devices never count time equally fast, so the speed is measured as well.
Where the video was paused, or the other file has nothing, the parts are treated one by one.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from . import audio, ffmpeg

RATE, HOP, SIZE = 8000, 80, 512         # for comparing: samples per second, and the steps and windows of the features
STEPS = RATE // HOP                     # per second
CHUNK = 12.0                            # seconds that are looked for in one go
SPEEDS = (1.0, 25 / 24, 24 / 25)        # films run faster on European television and discs
DRIFT = 0.003                           # how much faster one recorder may be than another
CLEAR = 7.0                             # how far the right place stands out from wrong ones
FADE = 0.05                             # seconds from one source to the other


class SoundError(ValueError):
    pass


class Piece(NamedTuple):
    """From ``start`` to ``end`` in the video, the other file runs from ``at``, ``speed`` times as fast."""
    start: float
    end: float
    at: float
    speed: float


@dataclass(frozen=True)
class Soundtrack:
    path: str
    stream: int
    pieces: tuple[Piece, ...]
    level: float = 1.0          # what the video's own sound is multiplied with, where it has to fill in

    def __str__(self) -> str:
        return json.dumps([self.path, self.stream, round(self.level, 4), [[round(v, 9) for v in p] for p in self.pieces]], ensure_ascii=False)

    @classmethod
    def parse(cls, text: str) -> "Soundtrack":
        try:
            path, stream, level, pieces = json.loads(text)
            made = cls(str(path), int(stream), tuple(Piece(*map(float, p)) for p in pieces), float(level))
            if not (made.pieces and 0 <= made.stream < 100 and 0 <= made.level < 1000 and all(
                    0 <= p.start < p.end < 1e6 and 0 <= p.at < 1e6 and 0.9 < p.speed < 1.1 for p in made.pieces)):
                raise ValueError
            return made
        except (ValueError, TypeError):
            raise SoundError("The other sound could not be read") from None


# --- Lining up --------------------------------------------------------------------------------

def _samples(path: str, stream: int, stop: Callable[[], bool], tell: Callable[[float], None] = lambda _s: None) -> np.ndarray:
    """All of a sound as mono, with gaps kept as silence."""
    process = ffmpeg._Process(["-i", path, "-map", f"0:a:{stream}", "-af", f"aresample={RATE}:async=1:first_pts=0", "-ac", "1", "-ar", str(RATE),
                               "-f", "s16le", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    parts, seconds = [], 0
    try:
        while data := audio._exactly(process.process.stdout, RATE * 2 * 60):
            if stop():
                raise InterruptedError
            parts.append(np.frombuffer(data[:len(data) // 2 * 2], "<i2"))
            seconds += 60
            tell(seconds)
        if process.process.wait() and not parts:
            raise ffmpeg.FFmpegError(f"Could not read the audio: {process.error()}")
    finally:
        process.kill()
    return np.concatenate(parts) if parts else np.zeros(0, np.int16)


_EDGES = np.unique(np.round(np.geomspace(200, 3500, 21) * SIZE / RATE).astype(int))


def features(sound: np.ndarray) -> np.ndarray:
    """How suddenly each of some bands gets louder, ``[band, step]``. That is much the same in a room and at the source."""
    window, out = np.hanning(SIZE).astype(np.float32), []
    padded = np.pad(sound.astype(np.float32), (SIZE // 2, SIZE))
    floor = (np.sqrt(np.mean(np.square(padded))) * 0.003 + 0.1) ** 2 * SIZE
    count = len(sound) // HOP
    for first in range(0, count, 30000):
        frames = np.lib.stride_tricks.sliding_window_view(padded[first * HOP:(min(count, first + 30000) - 1) * HOP + SIZE], SIZE)[::HOP]
        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        out.append(np.log(np.add.reduceat(power[:, :_EDGES[-1]], _EDGES[:-1], axis=1) + floor).astype(np.float32))
    if not out:
        return np.zeros((len(_EDGES) - 1, 0), np.float32)
    level = np.concatenate(out).T
    rise = np.clip(np.pad(level, ((0, 0), (0, 4)), mode="edge")[:, 4:] - level, 0, None)
    rise = np.pad(rise, ((0, 0), (2, 0)))[:, :count]
    # Even out quiet and loud passages, as the automatic volume of a phone does.
    around = np.cumsum(np.pad(rise ** 2, ((0, 0), (2 * STEPS + 1, 2 * STEPS)), mode="edge"), axis=1, dtype=np.float64)
    rise = np.minimum(rise / np.sqrt((around[:, 4 * STEPS:] - around[:, :-4 * STEPS])[:, :count] / (4 * STEPS) + 0.01), 4)
    return (rise - rise.mean(axis=1, keepdims=True)).astype(np.float32)


class _Search:
    """Finds where in a long sound short ones come from."""

    def __init__(self, whole: np.ndarray, longest: int):
        self.size = 1 << int(np.ceil(np.log2(whole.shape[1] + longest)))
        self.count, self.longest = whole.shape[1], longest
        self.whole = np.stack([np.fft.rfft(band, self.size) for band in whole]).astype(np.complex64)

    def places(self, chunk: np.ndarray, most: int = 4) -> list[tuple[float, float]]:
        """The likeliest places as (how clear it is, step), which may lie before the beginning."""
        spectrum = sum(w * np.conj(np.fft.rfft(band, self.size)) for w, band in zip(self.whole, chunk))
        fit = np.roll(np.fft.irfft(spectrum, self.size).astype(np.float32), self.longest)[:self.count + self.longest]
        spread = 1.4826 * float(np.median(np.abs(fit - np.median(fit)))) + 1e-9
        out = []
        for _ in range(most):
            best = int(fit.argmax())
            out.append((float(fit[best]) / spread, best - self.longest))
            fit[max(0, best - 15):best + 16] = -np.inf
        return out


class _Line(NamedTuple):
    at: float           # the other file's time at the start of the video
    speed: float
    fits: tuple[int, ...]    # the chunks that agree


def _lines(times: list[float], places: list[list[tuple[float, float]]], base: float) -> list[_Line]:
    """Straight stretches through what was found for each chunk. A new one starts where the video was paused."""
    points = [(number, t, u, clear) for number, (t, found) in enumerate(zip(times, places)) for clear, u in found]
    left, lines = {p[0] for p in points}, []
    while left:
        now = [p for p in points if p[0] in left]
        t, u, clear, number = (np.array([p[i] for p in now], float) for i in (1, 2, 3, 0))
        best, best_score = None, 0.0
        strongest = np.argsort(-clear)[:60]
        for i in strongest:
            speeds = {lines[0].speed} if lines else {base}
            for j in strongest:
                if abs(t[j] - t[i]) >= CHUNK and abs((speed := (u[j] - u[i]) / (t[j] - t[i])) / base - 1) < DRIFT:
                    speeds.add(speed)
            for speed in speeds:
                near = np.abs(u - u[i] - speed * (t - t[i])) < 0.04
                score = float(np.minimum(clear[near], 20).sum())
                if score > best_score:
                    best, best_score = (u[i] - speed * t[i], speed, near), score
        fits = tuple(sorted({int(n) for n in number[best[2]]}))
        if len(fits) < (2 if lines else 1):
            break
        lines.append(_Line(float(best[0]), float(best[1]), fits))
        left -= set(fits)
        if len(lines) == 40:
            break
    return lines


def _clearness(video: np.ndarray, other: np.ndarray, start: float, end: float, line: _Line) -> float:
    """How much better a stretch of the video fits the other file here than a little earlier or later."""
    steps = np.arange(int(start * STEPS), min(int(end * STEPS), video.shape[1]))
    where = np.round((line.at + line.speed * steps / STEPS) * STEPS).astype(int)
    shifts = np.r_[0, np.arange(40, 1240, 24), -np.arange(40, 1240, 24)]
    fit = []
    for shift in shifts:
        inside = (where + shift >= 0) & (where + shift < other.shape[1])
        fit.append(float((video[:, steps[inside]] * other[:, where[inside] + shift]).sum()) / np.sqrt(max(inside.sum(), 1)) if inside.sum() > STEPS else np.nan)
    wrong = np.array(fit[1:])[~np.isnan(fit[1:])]
    return (fit[0] - wrong.mean()) / (wrong.std() + 1e-9) if len(wrong) > 10 and not np.isnan(fit[0]) else 0.0


def _refined(video: np.ndarray, other: np.ndarray, line: _Line, start: float, end: float) -> _Line:
    """Compare the waves themselves, which is a lot more exact."""
    size, reach = 1 << 16, round(0.06 * RATE)           # 8 seconds
    low, high = (round(f * size / RATE) for f in (200, 3400))
    times, off, trust = [], [], []
    for begin in np.linspace(start, max(start, end - size / RATE), int(np.clip((end - start) / 8, 1, 60))):
        a = video[int(begin * RATE):int(begin * RATE) + size].astype(np.float32)
        middle = begin + len(a) / RATE / 2
        # Taken at the speed of the video, so that the waves stay together all along.
        where = (line.at + line.speed * (int(begin * RATE) + np.arange(len(a))) / RATE) * RATE
        first = int(where[0]) if len(a) else 0
        b = other[max(0, first):max(0, int(where[-1]) + 2)].astype(np.float32) if len(a) else a
        if len(a) < 2 * RATE or first < 0 or len(b) < len(a) * 0.9 or not a.any() or not b.any():
            continue
        b = np.interp(where - first, np.arange(len(b)), b)
        window = np.hanning(len(a))
        cross = np.fft.rfft(b * window, 2 * size) * np.conj(np.fft.rfft(a * window, 2 * size))
        cross[:2 * low], cross[2 * high:] = 0, 0
        wave = np.fft.irfft(cross / (np.abs(cross) + 1e-3 * np.abs(cross).max() + 1e-9), 2 * size)
        near = np.r_[wave[-reach:], wave[:reach + 1]]
        best = int(near.argmax())
        times.append(middle)
        off.append((best - reach) / RATE)
        trust.append(near[best] / (np.sqrt(np.mean(near ** 2)) + 1e-12))
    t, d, w = np.array(times), np.array(off), np.array(trust)
    good = w > 6
    if good.sum() < 1:
        return line
    t, d = t[good], d[good]
    slope, base = 0.0, float(np.median(d))
    if len(t) >= 4 and np.ptp(t) > 30:
        i, j = np.triu_indices(len(t), 1)
        far = np.abs(t[j] - t[i]) > np.ptp(t) / 4
        slope = float(np.median((d[j] - d[i])[far] / (t[j] - t[i])[far]))
        base = float(np.median(d - slope * t))
        near = np.abs(d - base - slope * t) < 0.004
        if near.sum() >= 4:
            slope, base = map(float, np.polyfit(t[near], d[near], 1))
    return line._replace(at=line.at + base, speed=line.speed + slope)


def _switch(video: np.ndarray, other: np.ndarray, before: _Line, after: _Line, start: float, end: float) -> float:
    """When the video jumps from one line to the next."""
    def fits(line: _Line) -> np.ndarray:
        where = np.round((line.at + line.speed * steps / STEPS) * STEPS).astype(int)
        inside = (where >= 0) & (where < other.shape[1])
        return np.where(inside, (video[:, steps] * other[:, np.clip(where, 0, other.shape[1] - 1)]).sum(axis=0), 0)

    steps = np.arange(max(0, int(start * STEPS)), min(int(end * STEPS), video.shape[1]))
    if len(steps) < 2:
        return start
    gain = np.cumsum(fits(before) - fits(after))
    return float(steps[int(gain.argmax())] + 1) / STEPS


def find(info: ffmpeg.VideoInfo, path: str, message: Callable[[str], None] = lambda _m: None, stop: Callable[[], bool] = lambda: False) -> Soundtrack:
    """Line up the sound of another file, or raise a ``SoundError``."""
    if not info.audio:
        raise SoundError("This video has no sound, so there is nothing to compare with.")
    out, _ = ffmpeg.run(["-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", path], tool_name="ffprobe")
    about = json.loads(out)
    streams = sum(s.get("codec_type") == "audio" for s in about.get("streams", []))
    if not streams:
        raise SoundError("That file has no sound.")
    length = float(about.get("format", {}).get("duration") or 0)

    def telling(what: str, total: float):
        return lambda seconds: message(f"{what}, {min(99, int(100 * seconds / max(total, 1)))}%")

    message("Reading the sound of the video")
    own = _samples(info.path, 0, stop, telling("Reading the sound of the video", info.duration))
    video = features(own)
    if video.shape[1] < 3 * STEPS or not video.any():
        raise SoundError("This video has too little sound to compare with.")
    seconds = video.shape[1] / STEPS
    chunk = min(CHUNK, seconds)
    count = 1 if seconds <= CHUNK else int(np.clip(np.ceil((seconds - chunk) / (CHUNK / 2)) + 1, 2, 160))
    starts = np.linspace(0, seconds - chunk, count)

    def look(search: _Search, numbers: list[int], speed: float) -> list[tuple[int, list[tuple[float, float]]]]:
        """Where each of these chunks may come from."""
        found = []
        for number in numbers:
            if stop():
                raise InterruptedError
            message(f"Lining up the sound, {100 * len(found) // len(numbers)}%")
            piece = video[:, int(starts[number] * STEPS):int(starts[number] * STEPS) + int(chunk * STEPS)]
            if speed != 1:
                at = np.arange(int(piece.shape[1] * speed)) / speed
                piece = np.stack([np.interp(at, np.arange(piece.shape[1]), band) for band in piece])
            found.append((number, [(clear, place / STEPS) for clear, place in search.places(piece)]))
        return found

    # A few of them show at which speed it runs, and whether it is the same sound at all.
    few, best = sorted({round(n) for n in np.linspace(0, count - 1, 14)}), None
    for stream in range(min(streams, 6)):           # films come with several languages
        message("Reading the other sound")
        sound = _samples(path, stream, stop, telling("Reading the other sound", length))
        other = features(sound)
        if other.shape[1] < 3 * STEPS or not other.any():
            continue
        search = _Search(other, int(CHUNK * STEPS * 1.1))
        for speed in SPEEDS:
            clear, lines = _judge(video, other, starts, look(search, few, speed), speed, seconds)
            if best is None or clear > best[0]:
                best = clear, stream, sound, other, lines, search, speed
        if best and best[0] > 4 * CLEAR:
            break
    if best is None or best[0] < CLEAR:
        raise SoundError("This does not seem to be the same sound. Choose a file that was recorded at the same time, or the film itself.")
    _clear, stream, sound, other, lines, search, speed = best
    if count > len(few):
        lines = _judge(video, other, starts, look(search, list(range(count)), speed), speed, seconds)[1] or lines
    message("Comparing the waves")
    pieces = _pieces(own, sound, video, other, lines, starts, chunk, seconds, max(info.duration, seconds))
    if not pieces:
        raise SoundError("The two sounds have too little in common.")
    return Soundtrack(str(path), stream, tuple(pieces), _level(own, sound, pieces))


def _judge(video, other, starts, places, speed: float, seconds: float) -> tuple[float, list[_Line]]:
    known = dict(places)
    numbers = sorted(known)
    lines = _lines([float(starts[n]) for n in numbers], [known[n] for n in numbers], speed)
    lines = [line._replace(fits=tuple(numbers[i] for i in line.fits)) for line in lines]
    kept = []
    for line in lines:
        first, last = float(starts[line.fits[0]]), min(seconds, float(starts[line.fits[-1]]) + CHUNK)
        clear = _clearness(video, other, first, last, line)
        if clear >= CLEAR or not kept and line is lines[0]:
            kept.append((clear, line))
    if not kept:
        return 0.0, []
    # A tune that plays in both by chance fits as clearly, but only here and there.
    share = sum(len(line.fits) for _clear, line in kept) / len(numbers)
    return kept[0][0] * min(1.0, 1.5 * share), [line for _clear, line in kept]


def _pieces(own, sound, video, other, lines: list[_Line], starts, chunk: float, seconds: float, duration: float) -> list[Piece]:
    """Which line holds from when to when."""
    owner = {}
    for line in reversed(lines):        # the clearest one last, so that it wins
        owner |= dict.fromkeys(line.fits, line)
    runs: list[list] = []               # [line, first chunk, last chunk]
    for number in sorted(owner):
        if runs and runs[-1][0] is owner[number]:
            runs[-1][2] = number
        else:
            runs.append([owner[number], number, number])
    # A single chunk between two of the same line is a mistake, such as a tune that comes back.
    runs = [r for i, r in enumerate(runs) if not (0 < i < len(runs) - 1 and r[1] == r[2] and runs[i - 1][0] is runs[i + 1][0])]
    joined: list[list] = []
    for run in runs:
        if joined and joined[-1][0] is run[0]:
            joined[-1][2] = run[2]
        else:
            joined.append(run)
    spans, begin = [], 0.0
    for i, (line, first, last) in enumerate(joined):
        end = duration if i == len(joined) - 1 else _switch(video, other, line, joined[i + 1][0], float(starts[last]), float(starts[joined[i + 1][1]]) + chunk)
        if end - begin > 1:
            spans.append((line, begin, end))
        begin = max(begin, end)
    pieces, available = [], len(sound) / RATE
    for line, start, end in spans:
        line = _refined(own, sound, line, start, min(end, seconds))
        # Only as far as the other file goes.
        start, end = max(start, -line.at / line.speed), min(end, (available - line.at) / line.speed)
        if end - start > 0.5:
            pieces.append(Piece(start, end, max(0.0, line.at + line.speed * start), line.speed))
    return pieces


def _level(own: np.ndarray, sound: np.ndarray, pieces: list[Piece]) -> float:
    """How much louder the other sound is."""
    mine = np.concatenate([own[int(p.start * RATE):int(p.end * RATE)] for p in pieces]).astype(np.float32)
    theirs = np.concatenate([sound[int(p.at * RATE):int((p.at + (p.end - p.start) * p.speed) * RATE)] for p in pieces]).astype(np.float32)
    a, b = (float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0 for x in (mine, theirs))
    return float(np.clip(b / a, 0.05, 8)) if a > 0 and b > 0 else 1.0


# --- Swapping ---------------------------------------------------------------------------------

def _reader(path: str, stream: int, start: float, seconds: float, channels: int, speed: float = 1.0):
    """48 kHz samples. A speed is given to FFmpeg as two rates, which is exact to a tenth of a millionth."""
    turn = [f"asetrate={round(10_000_000 * speed)}", "aresample=10000000", f"asetrate={audio.RATE}"] if speed != 1 else []
    chain = [f"aresample={audio.RATE}:async=1:first_pts=0", f"aformat=channel_layouts={'mono' if channels == 1 else 'stereo'}", *turn]
    return ffmpeg._Process([*(["-ss", f"{start:.6f}"] if start > 0 else []), "-t", f"{seconds * speed + 0.5:.6f}", "-i", path, "-map", f"0:a:{stream}",
                            "-af", ",".join(chain), "-ac", str(channels), "-f", "f32le", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)


def write(info: ffmpeg.VideoInfo, track: Soundtrack, target: Path, *, start: float = 0.0, duration: float | None = None,
          progress: Callable[[float], None] = lambda _p: None, stop: Callable[[], bool] = lambda: False) -> ffmpeg.VideoInfo:
    """Write the new sound of a stretch of the video to ``target``. Returns it as if it were a video of its own, which starts at 0."""
    if not Path(track.path).is_file():
        raise ffmpeg.FFmpegError(f"The other sound is gone: {track.path}")
    seconds = duration if duration is not None else max(0.0, info.duration - start)
    other = dataclasses.replace(info, path=track.path)
    channels = min(2, max(audio._channels(other, track.stream), audio._channels(info, 0) if info.audio else 1))
    total, half = round(seconds * audio.RATE), round(FADE * audio.RATE / 2)
    # Every stretch is written a little longer, and faded into the next one.
    spans, now = [], start
    for piece in track.pieces:
        a, b = max(piece.start, start), min(piece.end, start + seconds)
        if b - a < 2 * FADE:
            continue
        if a - now > FADE:
            spans.append((now, a, None))
        else:
            a = now
        spans.append((a, b, piece))
        now = b
    if start + seconds - now > 1e-3 or not spans:
        spans.append((now, start + seconds, None))
    raw = ["-ar", str(audio.RATE), "-ac", str(channels), "-f", "f32le"]
    writer = ffmpeg._Process(["-y", *raw, "-i", "-", "-sample_fmt", "s32", "-c:a", "flac", "-compression_level", "2", "-f", "flac", str(target)],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    tail = np.zeros((0, channels), np.float32)          # the end of the stretch before, still to be faded out
    done = 0
    try:
        for number, (a, b, piece) in enumerate(spans):
            first, last = (round((v - start) * audio.RATE) for v in (a, b))
            last = total if number == len(spans) - 1 else last
            lead = min(half, first) if number else 0
            follow = 0 if number == len(spans) - 1 else half
            begin, count = a - lead / audio.RATE, last - first + lead + follow
            if piece:
                at = piece.at + (begin - piece.start) * piece.speed
                before = max(0, round(-at / piece.speed * audio.RATE))      # nothing there yet
                reader, gain = _reader(track.path, track.stream, max(0.0, at), count / audio.RATE, channels, piece.speed), 1.0
            else:
                before, gain = 0, track.level
                reader = _reader(info.path, 0, begin, count / audio.RATE, channels) if info.audio else None
            try:
                sent = 0
                while sent < count:
                    if stop():
                        raise InterruptedError
                    size = min(count - sent, audio.RATE * 8)
                    block = np.zeros((size, channels), np.float32)
                    skip = min(size, max(0, before - sent))
                    if reader and size > skip:
                        data = audio._exactly(reader.process.stdout, (size - skip) * channels * 4)
                        got = np.frombuffer(data[:len(data) // (4 * channels) * 4 * channels], "<f4").reshape(-1, channels)
                        block[skip:skip + len(got)] = got * gain
                    if len(tail) and sent == 0:
                        width = min(len(tail), size)
                        fade = ((np.arange(width) + 0.5) / width)[:, None].astype(np.float32)
                        block[:width] = block[:width] * fade + tail[:width] * (1 - fade)
                    sent += size
                    if sent == count and follow:
                        keep = min(2 * half, size)
                        tail, block = block[size - keep:].copy(), block[:size - keep]
                        # The next stretch begins ``half`` before the join, which is where this one stops for good.
                        done += len(block)
                        audio._write(writer, np.clip(block, -1, 1))
                    else:
                        done += len(block)
                        audio._write(writer, np.clip(block, -1, 1))
                    progress(min(1.0, done / max(total, 1)))
            finally:
                if reader:
                    reader.kill()
        writer.process.stdin.close()
        if writer.process.wait():
            raise ffmpeg.FFmpegError(f"Could not write the sound: {writer.error()}")
    finally:
        writer.kill()
    return dataclasses.replace(info, path=str(target), duration=seconds, audio=("flac",))
