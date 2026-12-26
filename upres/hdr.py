"""Turns ordinary video into HDR10: brighter highlights, for screens that can show them.

Ordinary video tops out at the brightness of white paper. What lies near the top, such as lamps,
sky and reflections, is given back some of the range that was squeezed out. Everything up to
middle brightness stays as an HDR screen shows ordinary video, and hues do not change.
"""

from __future__ import annotations

import functools
import struct
import zlib

import numpy as np

PEAKS = {"400": 400, "600": 600, "1000": 1000}   # the brightest result, in nits (candelas per square metre)
PAPER = 203                                      # where white of ordinary video belongs in HDR, by ITU-R BT.2408
KNEE, CURVE = 0.25, 1.6                          # how much light a color needs to become brighter, and how gently it starts
GRID = 65

_TO_BT2020 = np.array([[0.627404, 0.329283, 0.043313], [0.069097, 0.919540, 0.011362], [0.016391, 0.088013, 0.895595]])


def pq(nits: np.ndarray) -> np.ndarray:
    """The code from 0 to 1 that stands for a brightness (SMPTE ST 2084)."""
    y = np.clip(np.asarray(nits, np.float64) / 10000, 0, 1) ** 0.1593017578125
    return ((0.8359375 + 18.8515625 * y) / (1 + 18.6875 * y)) ** 78.84375


def convert(rgb: np.ndarray, peak: int) -> np.ndarray:
    """Ordinary colors from 0 to 1 (BT.709, as a screen with gamma 2.4 shows them) to HDR10 codes."""
    light = np.clip(np.asarray(rgb, np.float64), 0, 1) ** 2.4
    # The brightest channel decides for all three, so that colors keep their hue.
    rise = np.clip((light.max(axis=-1, keepdims=True) - KNEE) / (1 - KNEE), 0, 1) ** CURVE
    return pq((light * PAPER * (1 + (peak / PAPER - 1) * rise)) @ _TO_BT2020.T)


@functools.cache
def table(peak: int) -> str:
    """The conversion as a ``.cube`` file, which FFmpeg applies while it encodes."""
    axis = np.linspace(0, 1, GRID)
    blue, green, red = np.meshgrid(axis, axis, axis, indexing="ij")   # red changes fastest
    values = convert(np.stack([red, green, blue], axis=-1).reshape(-1, 3), peak)
    return f"LUT_3D_SIZE {GRID}\n" + "\n".join("%.6f %.6f %.6f" % tuple(v) for v in values) + "\n"


# --- Labels ---------------------------------------------------------------------------------
# Screens adapt to the brightness that a file says it was made for. FFmpeg takes that only from the
# video it reads, not from the command line. So frames are handed over as a minimal Matroska stream,
# whose header can say it.

def _element(id_: str, content: bytes) -> bytes:
    return bytes.fromhex(id_) + (len(content) | 1 << 56).to_bytes(8, "big") + content


def _number(id_: str, value: int) -> bytes:
    return _element(id_, value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big"))


def _fraction(id_: str, value: float) -> bytes:
    return _element(id_, struct.pack(">d", value))


def label_png(png: bytes, hybrid: bool = False) -> bytes:
    """Say in a 16-bit PNG file that its colors are HDR: BT.2020, as PQ or ``hybrid`` log-gamma."""
    chunk = b"cICP" + bytes([9, 18 if hybrid else 16, 0, 1])
    after_header = 8 + 25
    return png[:after_header] + struct.pack(">I", 4) + chunk + struct.pack(">I", zlib.crc32(chunk)) + png[after_header:]


_ENDLESS = b"\x01" + b"\xff" * 7
_CLUSTER = bytes.fromhex("1f43b675")


def stream_header(width: int, height: int, peak: int) -> bytes:
    """The start of a Matroska stream of 16-bit RGB frames."""
    screen = b"".join(_fraction(f"55d{n}", v) for n, v in zip("123456789a", (   # a P3 screen, as films are made on
        0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290, max(peak, 1000), 0.005)))
    color = _number("55b1", 0) + _number("55ba", 16) + _number("55bb", 9) + _number("55b9", 2) \
        + _number("55bc", peak) + _number("55bd", min(peak, 400)) + _element("55d0", screen)
    video = _number("b0", width) + _number("ba", height) + _element("2eb524", b"RGB\x30") + _element("55b0", color)
    track = _number("d7", 1) + _number("73c5", 1) + _number("83", 1) + _element("86", b"V_UNCOMPRESSED") + _element("e0", video)
    return _element("1a45dfa3", _number("4286", 1) + _number("42f7", 1) + _number("42f2", 4) + _number("42f3", 8)
                    + _element("4282", b"matroska") + _number("4287", 4) + _number("4285", 2)) \
        + bytes.fromhex("18538067") + _ENDLESS + _element("1549a966", _number("2ad7b1", 1_000_000)) + _element("1654ae6b", _element("ae", track))


def frame_header(number: int, size: int) -> bytes:
    """What goes in front of a frame. Its time is only a count, because the encoder is told the rate."""
    block = b"\xa3" + (size + 4 | 1 << 56).to_bytes(8, "big") + b"\x81\x00\x00\x80"
    time = _number("e7", number)
    return _CLUSTER + (len(time) + len(block) + size | 1 << 56).to_bytes(8, "big") + time + block
