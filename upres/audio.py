"""Cleans up sound: mains hum, room echo, tape hiss and uneven volume."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import ffmpeg

RATE = 48000
_SIZE, _HOP = 2048, 512
_WINDOW = np.sqrt(np.hanning(_SIZE + 1)[:-1]).astype(np.float32)
_NORM = _SIZE / _HOP / 2       # what overlapping squared windows add up to


@dataclass(frozen=True)
class Repair:
    hiss: float = 0.0           # 0..1
    hum: bool = False
    level: float = 0.0          # 0..1
    echo: float = 0.0           # 0..1

    @property
    def active(self) -> bool:
        return self.hiss > 0 or self.hum or self.level > 0 or self.echo > 0


def _read(info: ffmpeg.VideoInfo, stream: int, start: float, seconds: float, rate: int) -> np.ndarray:
    """Mono samples from -1 to 1."""
    data, _ = ffmpeg.run(["-v", "error", "-ss", f"{start:.4f}", "-t", f"{seconds:.4f}", "-i", info.path,
                          "-map", f"0:a:{stream}", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], binary=True)
    return np.frombuffer(data, "<f4")


def _excerpts(info, stream: int, start: float, duration: float, rate: int, count: int, seconds: float):
    """Short pieces spread over the selection, or all of it when it is short."""
    if duration <= count * seconds:
        return [_read(info, stream, start, duration, rate)]
    gap = (duration - seconds) / (count - 1)
    return [_read(info, stream, start + i * gap, seconds, rate) for i in range(count)]


def find_hum(pieces: list[np.ndarray], rate: int) -> list[float]:
    """Frequencies of mains hum and its overtones, or an empty list."""
    size = rate * 4
    spectra = [np.abs(np.fft.rfft(p[i:i + size] * np.hanning(size)))
               for p in pieces for i in range(0, len(p) - size + 1, size // 2)]
    if not spectra:
        return []
    steady, spacing = np.percentile(spectra, 20, axis=0), rate / size

    def peak(frequency: float, tolerance: float) -> tuple[float, float]:
        """(frequency, how far it stands out) of the strongest line near ``frequency``."""
        low, high = (int(round((frequency + s * tolerance) / spacing)) for s in (-1, 1))
        at = low + int(np.argmax(steady[low:high + 1]))
        around = np.r_[steady[max(1, at - 60):at - 6], steady[at + 7:at + 61]]
        return at * spacing, float(steady[at] / (np.median(around) + 1e-9)) if steady[at] > 1e-3 else 0.0

    def constant(frequency: float) -> bool:
        """Whether the line is there all the time. Notes of a tune come and go; hum does not."""
        step = rate // 4
        wave = np.exp(-2j * np.pi * frequency * np.arange(2 * step) / rate) * np.hanning(2 * step)
        sizes = [abs(np.dot(p[i:i + 2 * step], wave)) for p in pieces for i in range(0, len(p) - 2 * step + 1, step)]
        return np.percentile(sizes, 10) > 0.4 * np.median(sizes)

    best: list[float] = []
    for mains in (50.0, 60.0):
        found = [peak(mains * n, max(0.5, 0.006 * mains * n)) for n in range(1, 13)]
        clear = [i for i, (_, prominence) in enumerate(found) if prominence > 6]
        # 300 Hz and 600 Hz belong to both families, so a few overtones alone prove little.
        if not (len(clear) >= 4 or (0 in clear and len(clear) >= 2 and found[0][1] > 10)):
            continue
        if not any(constant(found[i][0]) for i in clear[:3]):
            continue
        base = float(np.median([found[i][0] / (i + 1) for i in clear]))
        # Speech and music cover some overtones up, so accept those on weaker evidence now.
        lines = [frequency for i, (frequency, prominence) in enumerate(found)
                 if prominence > 2 and abs(frequency - base * (i + 1)) < 0.6]
        if len(lines) > len(best):
            best = lines
    return best


def noise_profile(pieces: list[np.ndarray]) -> np.ndarray | None:
    """Average power of the background noise at each frequency, from the quietest moments."""
    frames = [np.lib.stride_tricks.sliding_window_view(p, _SIZE)[::_HOP] for p in pieces if len(p) >= _SIZE]
    if not frames:
        return None
    power = np.concatenate([np.abs(np.fft.rfft(f * _WINDOW, axis=1)) ** 2 for f in frames])
    loudness = power.sum(axis=1)
    power, loudness = power[loudness > 1e-7], loudness[loudness > 1e-7]     # leave out digital silence
    if len(power) < 20:
        return None
    quiet = power[loudness <= np.percentile(loudness, 10)].mean(axis=0)
    # Where something plays even in the quiet parts, trust the lowest moments of each
    # frequency. For noise, the 10th percentile of power is 0.105 of the average.
    lowest = np.percentile(power, 10, axis=0) / 0.105
    profile = np.minimum(quiet, 1.5 * lowest)
    return np.convolve(np.pad(profile, 2, mode="edge"), np.ones(5) / 5, "valid").astype(np.float32)


class NoiseReducer:
    """Turns down every frequency in proportion to how much of it is noise.

    Works on a stream of ``[samples, channels]`` blocks without shifting the sound in time.
    """

    def __init__(self, profile: np.ndarray, strength: float, channels: int):
        self._noise = np.maximum(profile, 1e-12)
        self._floor = 10 ** (-(6 + 20 * strength) / 20)
        self._over = 1.0 + 0.6 * strength
        self._pending = np.zeros((_SIZE - _HOP, channels), np.float32)   # so the first sample is fully covered
        self._tail = np.zeros((_SIZE - _HOP, channels), np.float32)
        self._clean = np.zeros((channels, _SIZE // 2 + 1), np.float32)   # signal to noise, one frame ago
        self._skip = _SIZE - _HOP
        self._owed = 0

    def push(self, block: np.ndarray) -> np.ndarray:
        self._owed += len(block)
        data = np.concatenate([self._pending, block])
        count = (len(data) - _SIZE) // _HOP + 1
        if count <= 0:
            self._pending = data
            return data[:0]
        out = np.zeros((count * _HOP + _SIZE - _HOP, data.shape[1]), np.float32)
        out[:_SIZE - _HOP] = self._tail
        for c in range(data.shape[1]):
            frames = np.lib.stride_tricks.sliding_window_view(data[:, c], _SIZE)[:count * _HOP:_HOP]
            spectra = np.fft.rfft(frames * _WINDOW, axis=1)
            gains = self._gains((np.abs(spectra) ** 2).astype(np.float32), c)
            pieces = np.fft.irfft(spectra * gains, _SIZE, axis=1).astype(np.float32) * (_WINDOW / _NORM)
            for i in range(count):
                out[i * _HOP:i * _HOP + _SIZE, c] += pieces[i]
        self._pending = data[count * _HOP:]
        self._tail = out[count * _HOP:].copy()
        done = out[:count * _HOP]
        dropped = min(self._skip, len(done))
        self._skip -= dropped
        done = done[dropped:]
        self._owed -= len(done)
        return done

    def _gains(self, power: np.ndarray, channel: int) -> np.ndarray:
        """Decision-directed Wiener filter, which avoids the warbling of plain subtraction."""
        ratio = power / (self._noise * self._over)
        gains, previous = np.empty_like(ratio), self._clean[channel]
        for i, now in enumerate(ratio):
            estimate = 0.94 * previous + 0.06 * np.maximum(now - 1, 0)
            gain = estimate / (1 + estimate)
            previous = gain * gain * now
            gains[i] = gain
        self._clean[channel] = previous
        return np.maximum(gains, self._floor)

    def flush(self) -> np.ndarray:
        owed = self._owed
        return self.push(np.zeros((_SIZE + _HOP, self._pending.shape[1]), np.float32))[:owed]


class EchoReducer:
    """Makes a voice recorded across a room sound closer.

    First, whatever can be predicted from the sound 30 to 280 ms earlier is subtracted. That is
    reverberation, because speech itself is not predictable over that distance (the method is
    known as weighted prediction error). Then the remaining tail is turned down like noise.
    Works through pieces that overlap, with the same interface as ``NoiseReducer``.
    """
    PIECE, OVERLAP = 10 * RATE, RATE
    DELAY, TAPS = 3, 24                 # in hops of 10.7 ms

    def __init__(self, strength: float, channels: int):
        self._strength = strength
        self._pending = np.zeros((0, channels), np.float32)
        self._tail: np.ndarray | None = None       # the end of the piece before, still to be faded out

    def push(self, block: np.ndarray) -> np.ndarray:
        self._pending = np.concatenate([self._pending, block])
        done = []
        while len(self._pending) >= self.PIECE + self.OVERLAP:
            done.append(self._piece(self._pending[:self.PIECE], last=False))
            self._pending = self._pending[self.PIECE - self.OVERLAP:]
        return np.concatenate(done) if done else self._pending[:0]

    def flush(self) -> np.ndarray:
        rest, self._pending = self._pending, self._pending[:0]
        return self._piece(rest, last=True) if len(rest) else rest

    def _piece(self, data: np.ndarray, last: bool) -> np.ndarray:
        out = np.stack([self._clean(channel) for channel in data.T], axis=1)
        if self._tail is not None:
            # The start of a piece has no past to predict from, so switch over in the later half.
            half, count = self.OVERLAP // 2, min(self.OVERLAP, len(out))
            fade = np.clip((np.arange(count) - half) / half, 0, 1).astype(np.float32)[:, None]
            out[:count] = out[:count] * fade + self._tail[:count] * (1 - fade)
        if last:
            return out
        self._tail = out[-self.OVERLAP:]
        return out[:-self.OVERLAP]

    def _clean(self, sound: np.ndarray) -> np.ndarray:
        padded = np.pad(sound, (_SIZE, _SIZE + _HOP))
        frames = np.lib.stride_tricks.sliding_window_view(padded, _SIZE)[::_HOP]
        spectra = np.fft.rfft(frames * _WINDOW, axis=1).astype(np.complex64).T       # [frequency, time]
        count, reach = spectra.shape[1], self.DELAY + self.TAPS
        if count <= 2 * reach or np.abs(sound).max() < 1e-5:
            return sound.copy()

        earlier = np.pad(spectra, ((0, 0), (reach - 1, 0)))
        past = np.lib.stride_tricks.sliding_window_view(earlier, self.TAPS, axis=1)[:, :count]    # [f, t, taps]
        dry, floor = spectra, 1e-6 * np.mean(np.abs(spectra) ** 2) + 1e-9
        eye = np.eye(self.TAPS, dtype=np.complex64)
        for _ in range(3):
            power = np.abs(dry) ** 2
            power = np.maximum((np.pad(power, ((0, 0), (1, 1)), mode="edge")[:, :-2] + power
                                + np.pad(power, ((0, 0), (1, 1)), mode="edge")[:, 2:]) / 3, floor)
            weighted = past.conj() / power[..., None]
            square = weighted.transpose(0, 2, 1) @ past
            load = np.trace(square, axis1=1, axis2=2).real / self.TAPS
            target = weighted.transpose(0, 2, 1) @ spectra[..., None]
            filters = np.linalg.solve(square + (1e-3 * load + 1e-6)[:, None, None] * eye, target)
            dry = spectra - (past @ filters)[..., 0]
        dry = spectra + min(1.0, 2 * self._strength) * (dry - spectra)

        # Sound from 50 ms ago, decayed as in a room where echo takes half a second to fade.
        power = np.abs(dry) ** 2
        late, tail = np.zeros_like(power), np.zeros(len(power), np.float32)
        for t in range(5, count):
            tail = 0.6 * tail + 0.4 * power[:, t - 5]
            late[:, t] = 0.25 * tail
        ratio, over = power / (late * (0.15 + 0.85 * self._strength) + floor), 10 ** (-(2 + 12 * self._strength) / 20)
        gains, previous = np.empty_like(ratio), ratio[:, 0]
        for t in range(count):
            estimate = 0.5 * previous + 0.5 * np.maximum(ratio[:, t] - 1, 0)
            gain = estimate / (1 + estimate)
            previous, gains[:, t] = gain * gain * ratio[:, t], np.maximum(gain, over)

        pieces = np.fft.irfft((dry * gains).T, _SIZE, axis=1).astype(np.float32) * (_WINDOW / _NORM)
        out = np.zeros(len(padded) + _SIZE, np.float32)
        for i, piece in enumerate(pieces):
            out[i * _HOP:i * _HOP + _SIZE] += piece
        return out[_SIZE:_SIZE + len(sound)]


def _filters(hum: list[float]) -> str:
    notches = [f"bandreject=f={f:.2f}:width_type=h:w={max(2.0, 0.012 * f):.2f}" for f in hum]
    return ",".join([*notches, "anull"])


def _leveller(strength: float) -> str:
    if strength <= 0:
        return "anull"
    # A quiet passage may be raised by up to this factor. Long smoothing avoids pumping.
    return f"dynaudnorm=f=300:g=13:p=0.89:m={1 + 11 * strength:.2f}:b=1,alimiter=limit=0.95:level=0:latency=1"


def measure(info: ffmpeg.VideoInfo, stream: int = 0) -> dict:
    """What is wrong with the sound, for suggesting settings."""
    low = _excerpts(info, stream, 0, info.duration, 4000, 4, 12)
    profile = noise_profile(_excerpts(info, stream, 0, info.duration, RATE, 10, 5))
    pieces = [p for p in low if len(p)]
    loud = np.sqrt(np.mean(np.concatenate(pieces) ** 2)) if pieces else 0.0
    # Level of the noise between 2 and 12 kHz, where hiss is heard, relative to full scale.
    band = slice(round(2000 * _SIZE / RATE), round(12000 * _SIZE / RATE))
    hiss = -120.0 if profile is None else 10 * np.log10(2 * profile[band].sum() / _SIZE / (_WINDOW ** 2).sum() + 1e-12)
    return {"hum": bool(find_hum(low, 4000)), "hiss": round(float(hiss), 1),
            "loudness": round(float(20 * np.log10(loud + 1e-6)), 1)}


def clean(info: ffmpeg.VideoInfo, stream: int, repair: Repair, target: Path, *, start: float = 0.0,
          duration: float | None = None, progress: Callable[[float], None] = lambda _p: None,
          stop: Callable[[], bool] = lambda: False) -> Path:
    """Write a repaired copy of one audio track to ``target`` as FLAC."""
    length = duration if duration is not None else max(0.0, info.duration - start)
    # Learn from the whole video, so that a preview sounds the same as the export.
    hum = find_hum(_excerpts(info, stream, 0, info.duration, 4000, 4, 12), 4000) if repair.hum else []
    profile = noise_profile(_excerpts(info, stream, 0, info.duration, RATE, 10, 5)) if repair.hiss > 0 else None
    channels = _channels(info, stream)
    window = ["-ss", f"{start:.6f}"] if start > 0 else []
    window += ["-t", f"{duration:.6f}"] if duration is not None else []
    # The resampler fills gaps and a late start with silence, which keeps the sound in sync.
    raw = ["-ar", str(RATE), "-ac", str(channels), "-f", "f32le"]
    reader = ffmpeg._Process([*window, "-i", info.path, "-map", f"0:a:{stream}", "-af",
                              f"aresample={RATE}:async=1:first_pts=0,{_filters(hum)}", *raw, "-"],
                             stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    writer = ffmpeg._Process(["-y", *raw, "-i", "-", "-af", _leveller(repair.level), "-sample_fmt", "s32",
                              "-c:a", "flac", "-compression_level", "2", "-f", "flac", str(target)],
                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    steps = [EchoReducer(repair.echo, channels)] if repair.echo > 0 else []
    steps += [NoiseReducer(profile, repair.hiss, channels)] if profile is not None else []
    try:
        size, done = RATE * 8 * channels * 4, 0
        while chunk := _exactly(reader.process.stdout, size):
            if stop():
                raise InterruptedError
            block = np.frombuffer(chunk[:len(chunk) // (4 * channels) * 4 * channels], "<f4").reshape(-1, channels)
            done += len(block)
            for step in steps:
                block = step.push(block)
            _write(writer, block)
            progress(min(1.0, done / RATE / max(length, 0.1)))
        if reader.process.wait():
            raise ffmpeg.FFmpegError(f"Could not read the audio: {reader.error()}")
        for i, step in enumerate(steps):
            rest = step.flush()
            for later in steps[i + 1:]:
                rest = later.push(rest)
            _write(writer, rest)
        writer.process.stdin.close()
        if writer.process.wait():
            raise ffmpeg.FFmpegError(f"Could not clean the audio: {writer.error()}")
        return target
    finally:
        reader.kill()
        writer.kill()


def _channels(info: ffmpeg.VideoInfo, stream: int) -> int:
    out, _ = ffmpeg.run(["-v", "error", "-select_streams", f"a:{stream}", "-show_entries", "stream=channels",
                         "-of", "csv=p=0", info.path], tool_name="ffprobe")
    return max(1, int(out.strip().strip(",").splitlines()[0] or 1))


def _exactly(stream, size: int) -> bytes:
    """Read ``size`` bytes, or less at the end."""
    parts = []
    while size and (part := stream.read(size)):
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def _write(writer, block: np.ndarray):
    if not len(block):
        return
    try:
        view = memoryview(np.ascontiguousarray(block, "<f4")).cast("B")
        while view:
            view = view[writer.process.stdin.write(view):]
    except OSError as e:
        writer.process.wait()
        raise ffmpeg.FFmpegError(f"Could not clean the audio: {writer.error()}") from e
