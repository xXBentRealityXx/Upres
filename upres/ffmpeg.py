"""Everything that touches FFmpeg: probing, decoding, and encoding."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__, components, hdr


class FFmpegError(RuntimeError):
    pass


@functools.lru_cache
def tool(name: str) -> str:
    exe = name + (".exe" if sys.platform == "win32" else "")
    if found := components.program(exe) or shutil.which(name):
        return found
    folders = [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    for folder in folders:
        if (folder / exe).is_file():
            return str(folder / exe)
    raise FFmpegError(
        f"{name} was not found. Install FFmpeg (macOS: brew install ffmpeg, "
        "Ubuntu: sudo apt install ffmpeg) and start Upres again.")


def run(args: list[str], *, binary: bool = False, tool_name: str = "ffmpeg", timeout: float | None = None, cwd: Path | None = None):
    process = subprocess.run([tool(tool_name), "-hide_banner", *args], capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=timeout, cwd=cwd, **components.NO_WINDOW)
    if process.returncode:
        raise FFmpegError(_last_lines(process.stderr.decode(errors="replace")))
    out = process.stdout if binary else process.stdout.decode(errors="replace")
    return out, process.stderr.decode(errors="replace")


def _last_lines(text: str, count: int = 4) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join(lines[-count:]) or "FFmpeg failed without an error message"


# --- Probing --------------------------------------------------------------------

_STANDARD_RATES = [Fraction(n, d) for n, d in (
    (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1),
    (120000, 1001), (120, 1))]


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int              # stored pixels, after rotation is applied
    height: int
    display_width: int      # what a player would show, after pixel aspect ratio
    display_height: int
    fps: Fraction
    duration: float
    codec: str
    bits: int
    field_order: str
    color_space: str
    color_primaries: str
    color_transfer: str
    audio: tuple[str, ...]
    subtitles: tuple[str, ...]
    tone: str = ""          # the kind of HDR that it is in the file, if it is read as standard video
    frame: "Frame | None" = None    # how the picture was turned and cropped; the sizes above are those afterwards

    @property
    def hdr(self) -> bool:
        return self.color_transfer in ("smpte2084", "arib-std-b67")

    @property
    def frames(self) -> int:
        return max(1, round(self.duration * self.fps))

    @property
    def matrix(self) -> str:
        """The YUV matrix to decode with, guessing from size when the file does not say."""
        if self.color_space not in ("", "unknown", "reserved"):
            return ""  # FFmpeg reads the tag itself
        if self.hdr or self.tone:
            return "bt2020"
        return "bt709" if min(self.width, self.height) >= 720 else "smpte170m"


@dataclass(frozen=True)
class Frame:
    """What is done to the shape of the picture right after decoding: first it is turned, then cropped."""
    original: VideoInfo
    turn: int = 0                                # degrees clockwise
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)     # left, top, width, height

    def filters(self, factor: float = 1.0) -> list[str]:
        """As FFmpeg filters, for a picture that is ``factor`` as large as the original."""
        turn = {90: ["transpose=clock"], 180: ["hflip", "vflip"], 270: ["transpose=cclock"]}.get(self.turn, [])
        left, top, width, height = (round(v * factor) for v in self.crop)
        return [*turn, f"crop={width}:{height}:{left}:{top}"]

    def apply(self, picture: np.ndarray) -> np.ndarray:
        left, top, width, height = self.crop
        return np.rot90(picture, -self.turn // 90)[top:top + height, left:left + width]


def _tables() -> Path:
    """The folder with the tables that ``_flattened`` uses. FFmpeg runs in it, as the name of the folder may hold
    characters that mean something in a filter."""
    folder = components.data_dir() / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _flattened(info: VideoInfo) -> list[str]:
    """Filters that turn HDR into standard colors, for a video that is read that way."""
    if not info.tone:
        return []
    hybrid = info.tone == "arib-std-b67"
    table = _tables() / f"standard-{__version__}-{'hlg' if hybrid else 'pq'}.cube"
    if not table.exists():
        components.write_safely(table, hdr.flat_table(hybrid))
    return ["format=gbrp16le", f"lut3d=file={table.name}:interp=tetrahedral"]


def framed(info: VideoInfo, turn: int = 0, crop: str = "", standard: bool = False) -> VideoInfo:
    """The video turned clockwise and then cropped to ``crop``: left, top, right and bottom as parts of 1.

    With ``standard``, the colors of HDR video are turned into those of ordinary video whenever it is read.
    """
    info = plain(info)
    if standard and info.hdr:
        info = dataclasses.replace(info, tone=info.color_transfer, color_transfer="bt709", color_primaries="bt709")
    if not turn and not crop:
        return info
    width, height, shown_width, shown_height = info.width, info.height, info.display_width, info.display_height
    if turn % 180:
        width, height, shown_width, shown_height = height, width, shown_height, shown_width
    edges = [float(v) for v in crop.split(",")] if crop else [0, 0, 1, 1]
    # Even numbers, because most video stores color for two by two pixels.
    left, right = (2 * round(edge * width / 2) for edge in edges[0::2])
    top, bottom = (2 * round(edge * height / 2) for edge in edges[1::2])
    right, bottom = width if edges[2] > 0.9999 else right, height if edges[3] > 0.9999 else bottom
    area = left, top, right - left, bottom - top
    if min(area[2:]) < 16:
        raise FFmpegError("Too little of the picture is left. Crop less.")
    return dataclasses.replace(info, width=area[2], height=area[3], display_width=round(shown_width * area[2] / width),
                               display_height=round(shown_height * area[3] / height), frame=Frame(info, turn, area))


def plain(info: VideoInfo) -> VideoInfo:
    """The video as it is in the file."""
    return info.frame.original if info.frame else info


def _fraction(text: str | None) -> Fraction:
    try:
        return Fraction((text or "0").replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _frame_rate(stream: dict) -> Fraction:
    average, nominal = _fraction(stream.get("avg_frame_rate")), _fraction(stream.get("r_frame_rate"))
    rate = average or nominal or Fraction(25)
    if rate > 240:  # nonsense timebase-derived value
        rate = Fraction(25)
    # Phone recordings vary slightly around a standard rate. Snap to it.
    nearest = min(_STANDARD_RATES, key=lambda r: abs(r - rate))
    if abs(nearest - rate) / rate < Fraction(1, 2500):
        return nearest
    if nominal and nominal <= 240 and abs(nominal - rate) / rate < Fraction(1, 100):
        return nominal
    return rate.limit_denominator(1001)


def probe(path: str) -> VideoInfo:
    if not Path(path).is_file():
        raise FFmpegError(f"File not found: {path}")
    out, _ = run(["-v", "error", "-show_streams", "-show_format", "-of", "json", path], tool_name="ffprobe")
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not video or not video.get("width"):
        raise FFmpegError("This file does not contain any video.")
    width, height = video["width"], video["height"]
    sar = _fraction(video.get("sample_aspect_ratio")) or Fraction(1)
    rotation = next((int(d["rotation"]) for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if rotation % 180:
        width, height, sar = height, width, 1 / sar
    # Stretch the shorter direction instead of discarding pixels from the longer one.
    display = (round(width * sar), height) if sar >= 1 else (width, round(height / sar))
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    depth = re.search(r"p(\d\d)(?:le|be)|p0(\d\d)|(?:rgb|gbrp|gray)(\d\d)", video.get("pix_fmt", ""))
    bits = int(next(g for g in depth.groups() if g)) if depth else 8
    return VideoInfo(
        path=str(path), width=width, height=height, display_width=display[0], display_height=display[1],
        fps=_frame_rate(video), duration=duration, codec=video.get("codec_name", "?"), bits=bits,
        field_order=video.get("field_order", "unknown"), color_space=video.get("color_space", ""),
        color_primaries=video.get("color_primaries", ""), color_transfer=video.get("color_transfer", ""),
        audio=tuple(s.get("codec_name", "?") for s in streams if s["codec_type"] == "audio"),
        subtitles=tuple(s.get("codec_name", "?") for s in streams if s["codec_type"] == "subtitle"),
    )


def still(info: VideoInfo, time: float, max_height: int = 1080) -> bytes:
    """A quick JPEG of the source at ``time``, for scrubbing."""
    height = min(info.display_height, max_height)
    width = round(info.display_width * height / info.display_height)
    matrix = f":in_color_matrix={info.matrix}" if info.matrix else ""
    shape = "".join(f + "," for f in info.frame.filters()) if info.frame else ""
    flat = "".join(f + "," for f in _flattened(info))
    out, _ = run(["-v", "error", "-ss", f"{max(0, time):.4f}", "-i", os.path.abspath(info.path), "-map", "0:V:0",
                  "-frames:v", "1", "-vf", f"{shape}scale={width}:{height}{matrix}:out_range=pc,{flat}scale=out_color_matrix=bt601:out_range=pc,format=yuvj444p",
                  "-q:v", "2", "-f", "mjpeg", "-"], binary=True, timeout=60, cwd=_tables() if flat else None)
    return out


# --- Decoding -------------------------------------------------------------------

@dataclass(frozen=True)
class Cleanup:
    """Repairs that must happen on the original pixel grid, before anything else."""
    deinterlace: str = "off"   # off, on, double, telecine, or fields to leave them for deinterlace.py
    top_first: bool = True
    deblock: float = 0.0
    ai: bool = False           # see deinterlace.py; only for "on" and "double"

    def fps(self, source: Fraction) -> Fraction:
        return {"double": source * 2, "telecine": source * Fraction(4, 5)}.get(self.deinterlace, source)

    def filters(self) -> list[str]:
        """What turns fields into frames. Removing blocks comes later, as it needs no neighbours."""
        parity = "tff" if self.top_first else "bff"
        chain = []
        if self.deinterlace == "on":
            chain.append(f"bwdif=send_frame:{parity}:all")
        elif self.deinterlace == "double":
            chain.append(f"bwdif=send_field:{parity}:all")
        elif self.deinterlace == "telecine":
            order = "tff" if self.top_first else "bff"
            chain.append(f"fieldmatch=order={order}:combmatch=full,bwdif=send_frame:{parity}:interlaced,decimate")
        return chain


@functools.lru_cache
def has_filter(name: str) -> bool:
    return re.search(rf"^ \S+ {name} ", run(["-filters"])[0], re.M) is not None


def deblock_filter(strength: float, bits: int = 8) -> str:
    # spp re-compresses shifted copies and averages them, which also removes ringing around
    # edges. It is 8-bit only and missing from LGPL builds of FFmpeg.
    if bits == 8 and has_filter("spp"):
        return f"spp=4:{round(4 + 18 * strength)}"
    return (f"deblock=filter=strong:block=8:alpha={0.05 + 0.1 * strength:.3f}:beta={0.03 + 0.05 * strength:.3f}"
            f":gamma={0.03 + 0.05 * strength:.3f}:delta={0.03 + 0.05 * strength:.3f}")


class _Process:
    """An FFmpeg child process whose stderr is drained in the background."""

    def __init__(self, args: list[str], **pipes):
        self._tail = collections.deque(maxlen=30)
        self.process = subprocess.Popen([tool("ffmpeg"), "-hide_banner", "-v", "error", "-nostats", *args],
                                        stderr=subprocess.PIPE, bufsize=0, **pipes, **components.NO_WINDOW)
        self._drain = threading.Thread(target=self._read_errors, daemon=True)
        self._drain.start()

    def _read_errors(self):
        for line in self.process.stderr:
            self._tail.append(line.decode(errors="replace"))

    def error(self) -> str:
        self._drain.join(2)
        return _last_lines("".join(self._tail))

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


def key_frames_every(info: VideoInfo) -> float:
    """The longest time between two frames that can be read by themselves, near the start of a video, in seconds."""
    try:
        out, _ = run(["-v", "error", "-select_streams", "V:0", "-read_intervals", "%+40", "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", info.path],
                  tool_name="ffprobe", timeout=30)
    except (FFmpegError, subprocess.TimeoutExpired):
        return float("inf")
    times = []
    for line in out.splitlines():
        time, flags = (line.split(",") + [""])[:2]
        if "K" in flags and time not in ("", "N/A"):
            times.append(float(time))
    return float(np.diff(np.sort(times)).max()) if len(times) > 2 else float("inf")


_SEEKABLE = {".mp4", ".m4v", ".mov", ".mkv", ".webm"}


# Graphics cards decode H.264, H.265 and AV1 with a part made for it, tried in this order.
_CARDS = {"win32": ("cuda", "d3d11va"), "darwin": ("videotoolbox",)}.get(sys.platform, ("cuda", "vaapi"))
_LARGE = 1800 * 3840 * 2160             # pixels to read before it is worth finding out: a minute of 4K at 30 frames per second
_found: dict[tuple, str] = {}
_finding = threading.Lock()


def compare_reading(info: VideoInfo, frames: int = 45) -> dict[str, float]:
    """Frames per second when a video is watched in a small size, by the processor ("") and by each kind of
    graphics card that gives the same pictures."""
    start, right, rates = max(0.0, info.duration / 2 - 1), None, {}
    for card in ("", *_CARDS):
        decoder = Decoder(info, Cleanup(), start=start, duration=(frames + 1) / float(info.fps), small_width=min(320, info.width), card=card)
        try:
            pictures, began = [], 0.0
            for picture in decoder:
                began = began or time.perf_counter()        # without starting up, which is over soon
                pictures.append(picture)
            took = time.perf_counter() - began
        except FFmpegError:
            pictures = []
        finally:
            decoder.close()
        if len(pictures) < 8 or decoder.gave_up:
            continue
        if right is None:
            if card:
                break
            right = pictures
        elif len(pictures) != len(right) or any(np.abs(a.astype(np.int16) - b).max() > 4 for a, b in zip(pictures, right)):
            continue
        rates[card] = (len(pictures) - 1) / max(took, 1e-6)
    return rates


def _best_card(info: VideoInfo) -> str:
    """The graphics card's decoder if it is clearly faster for videos like this one, or nothing."""
    kind = info.codec, info.bits, info.width, info.height
    with _finding:
        if kind not in _found:
            rates = compare_reading(plain(info))
            best = max(rates, key=rates.get, default="")
            _found[kind] = best if best and rates[best] > 1.2 * rates[""] else ""
        return _found[kind]


class Decoder:
    """Iterates over a video as RGB arrays at a constant frame rate."""

    RARELY = 2

    def __init__(self, info: VideoInfo, cleanup: Cleanup, *, bits: int = 8,
                 start: float = 0.0, duration: float | None = None, first: int = 0, grey_width: int = 0,
                 small_width: int = 0, rarely: bool | None = None, card: str | None = None):
        """``first`` leaves out that many frames, and gives exactly the frames that would have followed.

        ``grey_width`` and ``small_width`` ask for small 8-bit greyscale or RGB copies instead.
        With ``rarely``, there are only ``RARELY`` frames per second. If it is True, they are key frames, which is a lot faster.
        ``card`` is the graphics card's decoder to use, or empty for the processor. Without it, small copies of long
        videos are read in the way that is faster, and all else by the processor, as the rest of the work takes longer.
        """
        if card is None:
            seconds = duration if duration is not None else info.duration - start
            large = seconds * float(info.fps) * plain(info).width * plain(info).height >= _LARGE
            card = _best_card(info) if large and (grey_width or small_width) and not rarely and not cleanup.filters() else ""
        self.shape = (info.height, info.width, 3)
        if grey_width:
            self.shape = (max(32, round(info.height * grey_width / info.width)), grey_width)
        self.dtype = np.dtype(np.uint8 if bits == 8 else "<u2")
        self.fps = cleanup.fps(info.fps)
        matrix = f"in_color_matrix={info.matrix}:" if info.matrix else ""
        select = []
        if first and cleanup.deinterlace != "telecine" and Path(info.path).suffix.lower() in _SEEKABLE:
            # Enter a little earlier, because deinterlacing looks at the frames before.
            skipped = max(0, first - 8) // 2 * 2
            start += float(skipped / self.fps)
            duration = None if duration is None else max(0.0, duration - float(skipped / self.fps))
            first -= skipped
        if first:   # files that cannot be entered at an exact place are read from the beginning
            select = [f"select=gte(n\\,{first})", "setpts=PTS-STARTPTS"]
        fields = cleanup.deinterlace == "fields"
        deblock = [deblock_filter(cleanup.deblock, info.bits)] if cleanup.deblock > 0 else []
        if fields and deblock:   # one field above the other, because mixed lines look like damage
            deblock = ["il=l=d:c=d", *deblock, "il=l=i:c=i"]
        filters = [*cleanup.filters(), f"fps={self.fps}:start_time=0", *select, *deblock,
                   *(info.frame.filters() if info.frame else []),
                   f"scale={'interl=1:' if fields else ''}{matrix}out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int",
                   f"format={'rgb24' if bits == 8 else 'rgb48le'}"]
        if grey_width:
            filters[-2:] = [f"scale={grey_width}:{self.shape[0]}:out_range=pc:flags=area", "format=gray"]
        elif small_width:
            self.shape = (max(32, round(info.height * small_width / info.width)), small_width, 3)
            filters[-2:] = [f"scale={small_width}:{self.shape[0]}:{matrix}out_range=pc:flags=area", "format=rgb24"]
        flat = _flattened(info)
        filters[-1:-1] = flat
        if rarely is not None:
            filters = [f"fps={self.RARELY}:start_time=0:round=near" if f.startswith("fps=") else f for f in filters]
        self.gave_up = self._closed = False
        args = ["-skip_frame", "nokey"] if rarely else []
        args += ["-ss", f"{start:.6f}"] if start > 0 else []
        if duration is not None:
            args += ["-t", f"{duration:.6f}"]
        self._start = lambda first: _Process([*first, *args, "-i", os.path.abspath(info.path), "-map", "0:V:0", "-vf", ",".join(filters),
                                              "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=_tables() if flat else None)
        self._card = card
        self._ffmpeg = self._start(["-xerror", "-hwaccel", card] if card else [])

    def __iter__(self):
        count = 0
        for frame in self._read():
            count += 1
            yield frame
        if self._card and self._ffmpeg.process.wait() and not self._closed:
            # The graphics card could not go on, for example because of damage in the file. The processor can.
            self.gave_up, self._card = True, ""
            self._ffmpeg.kill()
            self._ffmpeg = self._start([])
            yield from itertools.islice(self._read(), count, None)

    def _read(self):
        size = int(np.prod(self.shape)) * self.dtype.itemsize
        stream = self._ffmpeg.process.stdout
        produced = False
        while True:
            buffer = np.empty(size, np.uint8)
            view, filled = memoryview(buffer), 0
            while filled < size and (n := stream.readinto(view[filled:])):
                filled += n
            if filled < size:
                break
            produced = True
            yield buffer.view(self.dtype).reshape(self.shape)
        code = self._ffmpeg.process.wait()
        if code and not produced and not self._card:
            raise FFmpegError(f"Could not read the video: {self._ffmpeg.error()}")

    def close(self):
        self._closed = True
        self._ffmpeg.kill()


# --- Encoding -------------------------------------------------------------------

@dataclass(frozen=True)
class Codec:
    id: str
    name: str
    extension: str
    software: str
    hardware: tuple[str, ...] = ()
    crf: tuple[int, int, int] = (0, 0, 0)       # best, high, smaller
    cq: tuple[int, int, int] = (0, 0, 0)        # the same steps for hardware encoders


CODECS = {c.id: c for c in (
    Codec("h265", "H.265 / HEVC", "mp4", "libx265", ("hevc_nvenc", "hevc_videotoolbox", "hevc_qsv", "hevc_amf"),
          (14, 18, 23), (17, 21, 26)),
    Codec("h264", "H.264", "mp4", "libx264", ("h264_nvenc", "h264_videotoolbox", "h264_qsv", "h264_amf"),
          (13, 17, 21), (16, 20, 25)),
    Codec("av1", "AV1", "mp4", "libsvtav1", ("av1_nvenc", "av1_qsv", "av1_amf"), (16, 23, 32), (20, 26, 34)),
    Codec("prores", "ProRes 422 HQ", "mov", "prores_ks"),
    Codec("ffv1", "FFV1 (lossless)", "mkv", "ffv1"),
)}
QUALITIES = ("best", "high", "smaller")


@functools.lru_cache
def encoder_works(name: str) -> bool:
    """Being listed by FFmpeg does not mean the hardware exists, so try a real encode."""
    try:
        run(["-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=25", "-frames:v", "2",
             "-pix_fmt", "yuv420p", "-c:v", name, "-f", "null", "-"], timeout=30)
        return True
    except (FFmpegError, subprocess.TimeoutExpired):
        return False


def choose_encoder(codec: Codec, hardware: bool) -> str:
    if hardware:
        for name in codec.hardware:
            if encoder_works(name):
                return name
    return codec.software


def _encoder_args(encoder: str, codec: Codec, quality: str, bits: int) -> tuple[list[str], str]:
    """Returns (arguments, pixel format)."""
    step = QUALITIES.index(quality)
    crf, cq = str(codec.crf[step]), str(codec.cq[step])
    deep = bits > 8
    planar = "yuv420p10le" if deep else "yuv420p"
    if encoder == "libx264":
        return ["-preset", "medium", "-crf", crf], planar
    if encoder == "libx265":
        return ["-preset", "medium", "-crf", crf, "-x265-params", "log-level=error"], planar
    if encoder == "libsvtav1":
        return ["-preset", "6", "-crf", crf], planar
    if encoder == "prores_ks":
        return ["-profile:v", "3", "-vendor", "apl0"], "yuv422p10le"
    if encoder == "ffv1":
        return ["-level", "3", "-slices", "16", "-slicecrc", "1"], "yuv444p10le" if deep else "yuv444p"
    semi = "p010le" if deep else "yuv420p"
    if encoder.endswith("_nvenc"):
        return ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", cq, "-b:v", "0", "-spatial-aq", "1",
                *(["-temporal-aq", "1"] if encoder != "av1_nvenc" else []),
                *(["-profile:v", "main10"] if deep and encoder == "hevc_nvenc" else [])], semi
    if encoder.endswith("_videotoolbox"):
        return ["-q:v", str((75, 65, 50)[step]),
                *(["-profile:v", "main10"] if deep and encoder.startswith("hevc") else [])], semi
    if encoder.endswith("_qsv"):
        return ["-preset", "slower", "-global_quality", cq], "p010le" if deep else "nv12"
    return ["-quality", "quality", "-rc", "cqp", "-qp_i", cq, "-qp_p", cq], semi  # AMF


_AUDIO_COPY = {
    "mp4": {"aac", "mp3", "ac3", "eac3", "alac", "opus"},
    "mov": {"aac", "mp3", "ac3", "eac3", "alac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be"},
}
_LOSSLESS_AUDIO = {"flac", "alac", "pcm_s16le", "pcm_s24le", "pcm_s16be", "pcm_s24be", "pcm_s32le", "pcm_f32le"}
_TEXT_SUBTITLES = {"subrip", "ass", "ssa", "mov_text", "webvtt", "text"}


def _known(value: str) -> str:
    return "" if value in ("unknown", "reserved") else value


def _labels(matrix: str, primaries: str, transfer: str) -> tuple[str, list[str]]:
    """A filter and the arguments that say in a file what its colors mean.

    Newer FFmpeg goes by what the frames say and ignores the arguments, older FFmpeg does the opposite.
    """
    space = "bt2020nc" if matrix == "bt2020" else "bt709"
    return (f"setparams=colorspace={space}:color_primaries={primaries}:color_trc={transfer}:range=tv",
            ["-colorspace", space, "-color_primaries", primaries, "-color_trc", transfer, "-color_range", "tv"])


_HDR10 = "bt2020", "bt2020", "smpte2084"


def _colors(info: VideoInfo) -> tuple[str, str, str]:
    """The YUV matrix to encode with, the primaries and the transfer function."""
    if info.hdr:
        return "bt2020", _known(info.color_primaries) or "bt2020", info.color_transfer
    return "bt709", _known(info.color_primaries) or "bt709", _known(info.color_transfer) or "bt709"


def _container(path: Path, codec: str) -> list[str]:
    extension = path.suffix.lstrip(".").lower()
    tag = ["-tag:v", "hvc1"] if extension in ("mp4", "mov") and codec == "h265" else []
    return [*tag, "-f", {"mkv": "matroska"}.get(extension, extension)]


def piece_extension(codec: str) -> str:
    """For unfinished video. Matroska would round times to milliseconds, and the errors would show at each join."""
    return "mov" if codec == "ffv1" else CODECS[codec].extension


class Encoder:
    """Writes RGB frames to a file without sound."""

    def __init__(self, target: Path, info: VideoInfo, *, width: int, height: int, fps: Fraction,
                 input_bits: int, output_bits: int, codec: str, quality: str, encoder: str, hdr_peak: int = 0):
        """``encoder`` comes from ``choose_encoder``. ``hdr_peak`` in nits turns ordinary video into HDR."""
        encoder_args, pixel_format = _encoder_args(encoder, CODECS[codec], quality, output_bits)
        colors = _HDR10 if hdr_peak else _colors(info)
        label, tags = _labels(*colors)
        source = ["-f", "rawvideo", "-pix_fmt", "rgb24" if input_bits == 8 else "rgb48le", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
        convert = ""
        if hdr_peak:
            source = ["-f", "matroska", "-r", str(fps), "-i", "pipe:0"]
            # Named without its folder, whose name may hold characters that mean something in a filter.
            table = target.with_name(f"hdr-{hdr_peak}.cube")
            if not table.exists():
                table.write_text(hdr.table(hdr_peak))
            convert = f"format=gbrp16le,lut3d=file={table.name}:interp=tetrahedral,"
        filters = convert + (f"scale=out_color_matrix={colors[0]}:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_inp,"
                             f"format={pixel_format},setsar=1,{label}")
        self.target = target
        self._ffmpeg = _Process(["-y", *source, "-vf", filters, "-c:v", encoder, *encoder_args, *tags,
                                 *_container(target, codec), os.path.abspath(target)],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, cwd=target.parent)
        self._hdr = hdr.stream_header(width, height, hdr_peak) if hdr_peak else None   # to be sent first
        self._written = 0

    def _send(self, data):
        view = memoryview(data).cast("B")
        while view:
            view = view[self._ffmpeg.process.stdin.write(view):]

    def write(self, frame: np.ndarray):
        try:
            if self._hdr:
                frame = np.ascontiguousarray(frame, "<u2")
                self._send((b"" if self._written else self._hdr) + hdr.frame_header(self._written, frame.nbytes))
            self._send(np.ascontiguousarray(frame))
            self._written += 1
        except OSError as e:
            self._ffmpeg.process.wait()
            raise FFmpegError(f"The encoder stopped: {self._ffmpeg.error()}") from e

    def finish(self):
        self._ffmpeg.process.stdin.close()
        if self._ffmpeg.process.wait():
            message = self._ffmpeg.error()
            self.target.unlink(missing_ok=True)
            raise FFmpegError(f"Could not write the video: {message}")

    def abort(self):
        self._ffmpeg.kill()
        with contextlib.suppress(OSError):  # do not hide the error that led here
            self.target.unlink(missing_ok=True)


def hdr_comparison(stacked: Path, target: Path, info: VideoInfo, codec: str, peak: int = 0,
                   stop: Callable[[], bool] = lambda: False) -> bool:
    """Turn a clip with one picture above the other into HDR, for the window. False if it was stopped.

    Browsers show HDR video differently from each other. So the numbers that stand for HDR are
    written as if they were ordinary colors, and ``static/hdr.js`` gives them their meaning.
    """
    encoder = choose_encoder(CODECS[codec], True)
    options, pixel_format = _encoder_args(encoder, CODECS[codec], "high", 10)
    if encoder == "libsvtav1":
        options[options.index("-preset") + 1] = "10"      # the clip is only looked at once
    elif encoder == "libx265":
        options[options.index("-preset") + 1] = "veryfast"
    label, tags = _labels("bt709", "bt709", "iec61966-2-1")
    finish = f"scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_inp,format={pixel_format},setsar=1,{label}"
    plain = f"scale=in_color_matrix={_colors(info)[0]}:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int,format=gbrp16le"
    tables = [] if info.hdr else [target.with_name(f"{target.stem}-{name}.cube") for name in ("above", "below")]
    for table, brightest in zip(tables, (hdr.PAPER, peak or hdr.PAPER)):
        table.write_text(hdr.table(brightest))
    if tables:
        halves = ";".join(f"[{i}]crop=iw:ih/2:0:{i}*ih/2,lut3d=file={table.name}:interp=tetrahedral[{i}h]" for i, table in enumerate(tables))
        filters = f"[0:v]{plain},split[0][1];{halves};[0h][1h]vstack,{finish}[out]"
    else:
        filters = f"[0:v]{plain},{finish}[out]"
    process = _Process(["-y", "-i", os.path.abspath(stacked), "-filter_complex", filters, "-map", "[out]", "-c:v", encoder, *options, *tags,
                        *_container(target, codec), "-movflags", "+faststart", os.path.abspath(target)],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, cwd=target.parent)
    try:
        while process.process.poll() is None:
            if stop():
                return False
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.process.wait(0.1)
        if process.process.returncode:
            raise FFmpegError(f"Could not write the preview: {process.error()}")
        return True
    finally:
        process.kill()
        for table in tables:
            table.unlink(missing_ok=True)


def assemble(target: Path, folder: Path, pieces: list[tuple[Path, int]], info: VideoInfo, *, fps: Fraction, codec: str,
             start: float = 0.0, duration: float | None = None, sound: list[Path] | None = None, slow: int = 1, edited: bool = False,
             stop: Callable[[], bool] = lambda: False) -> bool:
    """Join encoded pieces and add the source's audio, subtitles and chapters. False if it was stopped.

    ``pieces`` are files somewhere in ``folder`` with their numbers of frames. ``sound`` holds repaired audio
    tracks to use instead of the source's own. ``slow`` stretches the sound to match video slowed by
    that factor, keeping its pitch. An ``edited`` video was put together from parts, and brings its own
    ``sound``. Subtitles and chapters would no longer fit it.
    """
    extension = target.suffix.lstrip(".").lower()
    # Durations are differences between rounded totals, so that rounding cannot add up.
    lines, frames, before = ["ffconcat version 1.0"], 0, 0
    for path, count in pieces:
        frames += count
        now = round(frames / fps * 1_000_000)
        # Next to a list whose path has a "#", FFmpeg would look for relative names in the wrong folder.
        name = os.path.abspath(path).replace("'", "'\\''")
        lines += [f"file 'file:{name}'", f"duration {(now - before) // 1_000_000}.{(now - before) % 1_000_000:06}"]
        before = now
    listing = folder / "pieces.txt"
    listing.write_text("\n".join(lines), encoding="utf-8")
    args = ["-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if start > 0:
        args += ["-ss", f"{start:.6f}"]
    if duration is not None:
        args += ["-t", f"{duration:.6f}"]
    args += ["-i", info.path]
    whole = slow == 1 and not edited
    for path in sound or []:
        args += ["-i", str(path)]
    args += ["-map", "0:v:0", "-c:v", "copy", "-map_metadata", "1", "-map_chapters", "1" if whole else "-1"]
    for i, name in enumerate([*info.audio, *["aac"] * len(sound or ())][:len(sound or ())] if edited else info.audio):
        args += ["-map", f"{2 + i}:a:0" if sound else f"1:a:{i}", *([f"-map_metadata:s:a:{i}", f"1:s:a:{i}"] if i < len(info.audio) else [])]
        if slow > 1:
            args += [f"-filter:a:{i}", ",".join(["atempo=0.5"] * (slow.bit_length() - 1))]
        keep = extension == "mkv" or name in _AUDIO_COPY.get(extension, ())
        if keep and not sound and slow == 1:
            args += [f"-c:a:{i}", "copy"]
        elif codec == "ffv1" or name in _LOSSLESS_AUDIO and extension != "mp4":
            args += [f"-c:a:{i}", "flac" if extension == "mkv" else "pcm_s24le"]
        else:
            args += [f"-c:a:{i}", "aac", f"-b:a:{i}", "256k"]
    position = 0
    # Subtitles would show at the wrong time in slowed video.
    for i, name in enumerate(info.subtitles if whole else ()):
        if extension == "mkv":
            choice = "srt" if name == "mov_text" else "copy"
        elif name in _TEXT_SUBTITLES:
            choice = "mov_text"
        else:
            continue  # picture subtitles cannot be stored in MP4 or MOV
        args += ["-map", f"1:s:{i}", f"-c:s:{position}", choice]
        position += 1
    if extension in ("mp4", "mov"):
        args += ["-movflags", "+faststart"]
    ffmpeg = _Process([*args, *_container(target, codec), str(target)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        while ffmpeg.process.poll() is None:
            if stop():
                return False
            with contextlib.suppress(subprocess.TimeoutExpired):
                ffmpeg.process.wait(0.2)
        if ffmpeg.process.returncode:
            raise FFmpegError(f"Could not write the video: {ffmpeg.error()}")
        return True
    finally:
        ffmpeg.kill()
        listing.unlink(missing_ok=True)
