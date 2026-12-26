"""Looks at a clip and works out what is wrong with it."""

from __future__ import annotations

import functools
import re

import cv2
import numpy as np

from . import audio, color, ffmpeg, ghosting, screen, stabilize
from .temporal import _Motion, _luma8, _spatial_noise


@functools.lru_cache(maxsize=64)
def detect_interlacing(info: ffmpeg.VideoInfo) -> tuple[str, bool]:
    """Returns (deinterlace mode, top field first) after inspecting real frames.

    File headers are often wrong about interlacing, so they are only used as a hint.
    """
    if info.height < 400:  # interlaced formats start at 480 lines
        return "off", True
    start = max(0.0, info.duration / 2 - 4)
    _, log = ffmpeg.run(["-ss", f"{start:.3f}", "-i", info.path, "-map", "0:V:0", "-vf", "idet",
                         "-frames:v", "200", "-f", "null", "-"], timeout=120)
    counts = re.findall(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)", log)
    if not counts:
        return "off", True
    top, bottom, progressive = map(int, counts[-1])
    interlaced = top + bottom
    # Interlaced material is consistent about which field comes first. A near-frozen or badly
    # compressed progressive clip scores a handful of frames either way.
    if max(top, bottom) < 0.9 * interlaced or interlaced < 8:
        return "off", True
    share = interlaced / max(1, interlaced + progressive)
    # Film carried on NTSC repeats a field in 2 frames of every 5, alternating top and bottom.
    # True interlaced video never repeats fields.
    repeats = re.findall(r"Repeated Fields:\s*Neither:\s*(\d+)\s*Top:\s*(\d+)\s*Bottom:\s*(\d+)", log)
    neither, again_top, again_bottom = map(int, repeats[-1]) if repeats else (1, 0, 0)
    repeated = again_top + again_bottom
    pulldown = (repeated > 0.08 * (neither + repeated)
                and min(again_top, again_bottom) > 0.4 * max(again_top, again_bottom))
    flagged = info.field_order in ("tt", "bb", "tb", "bt")
    if pulldown and abs(float(info.fps) - 29.97) < 0.05:
        mode = "telecine"
    elif share > 0.6 or (flagged and share > 0.05):
        mode = "on"
    else:
        mode = "off"
    return mode, top >= bottom


def _blockiness(luma: np.ndarray) -> float:
    """How much stronger edges are on the 8-pixel compression grid than off it (1 = no grid)."""
    ratios = []
    for image in (luma, luma.T):
        steps = np.abs(np.diff(image.astype(np.float32), axis=1))
        steps = np.minimum(steps, 12).mean(axis=0)
        columns = np.arange(1, steps.size + 1)
        grid, inside = steps[columns % 8 == 0], steps[columns % 8 != 0]
        if grid.size > 4:
            ratios.append(grid.mean() / max(inside.mean(), 0.15))
    return float(np.mean(ratios)) if ratios else 1.0


def _shake(info: ffmpeg.VideoInfo, start: float, length: float) -> float:
    """Average sudden camera movement per frame, in pixels of a 640-pixel-wide picture."""
    changes = []
    for position in (0.25, 0.6):
        decoder = ffmpeg.Decoder(info, ffmpeg.Cleanup(), start=start + length * position, duration=1.6,
                                 grey_width=min(stabilize.WIDTH, info.width))
        try:
            frames = list(decoder)
        finally:
            decoder.close()
        motions = [stabilize.camera_motion(a, b)[:2] for a, b in zip(frames, frames[1:])
                   if not color.is_cut(color.layout(a), color.layout(b)) and not np.array_equal(a, b)]
        if len(motions) > 5:
            changes.append(float(np.median(np.abs(np.diff(motions, axis=0)).max(axis=1))) * stabilize.WIDTH)
    return max(changes, default=0.0)


def _ghosting(info: ffmpeg.VideoInfo, cleanup: ffmpeg.Cleanup, start: float, length: float, marks, view) -> bool:
    """Whether a good part of the frames has something of their neighbours in them."""
    found = []
    for position in (0.15, 0.45, 0.75):
        decoder = ffmpeg.Decoder(info, cleanup, start=start + length * position, duration=34 / float(info.fps))
        try:
            frames = [f for f, _ in zip(decoder, range(30))]
        finally:
            decoder.close()
        if marks:
            frames = [screen.flatten(f, marks.corners, (view.width, view.height)) for f in frames]
        found.append(ghosting.portion(frames, float(info.fps)))
    return sum(found) / len(found) > 0.2


def analyze(info: ffmpeg.VideoInfo, corners: str = "", shape: str = "auto", start: float = 0.0, end: float = 0.0) -> dict:
    """Measure defects and return them with suggested settings.

    ``corners`` marks a filmed screen, so that the dark room around it is not judged. Only the
    picture from ``start`` to ``end`` counts, if they are given.
    """
    marks = screen.Marks.parse(corners) if corners else None
    view = screen.flat_info(info, corners, shape)
    mode, _ = detect_interlacing(ffmpeg.plain(info))
    noise, blocks, colors, length = [], [], [], (end or info.duration) - start
    motion = _Motion()
    for position in (0.2, 0.5, 0.8):
        # Interlaced frames are separated first, or combing would be measured as noise.
        cleanup = ffmpeg.Cleanup("on" if mode != "off" else "off")
        decoder = ffmpeg.Decoder(info, cleanup, start=start + length * position, duration=3 / float(info.fps) + 0.2)
        try:
            frames = [f for f, _ in zip(decoder, range(3))]
        finally:
            decoder.close()
        blocks += [_blockiness(_luma8(f, 1 << 20)) for f in frames[:1]]
        if marks:
            frames = [screen.flatten(f, marks.corners, (view.width, view.height)) for f in frames]
        for a, b in zip(frames, frames[1:]):
            a_luma, b_luma = _luma8(a, 1 << 20), _luma8(b, 1 << 20)
            flow = motion.flow(_luma8(a, _Motion.WIDTH), _luma8(b, _Motion.WIDTH))
            x, y = motion.maps(flow, a_luma.shape[1], a_luma.shape[0])
            gap = cv2.blur(cv2.absdiff(a_luma, cv2.remap(b_luma, x, y, cv2.INTER_CUBIC)).astype(np.float32), (7, 7))
            noise.append(min(float(np.percentile(gap, 40)), 3 * _spatial_noise(a_luma) + 0.6))
        colors += [m for m in map(color.measure, frames[:1]) if m.usable]

    level = float(np.median(noise)) if noise else 0.0
    block = float(np.median(blocks)) if blocks else 1.0
    short = min(view.display_width, view.display_height)
    findings = []
    if mode == "on":
        findings.append("Interlaced")
    elif mode == "telecine":
        findings.append("Film converted to NTSC (telecine)")
    findings.append("Heavy noise" if level > 5 else "Visible noise" if level > 2 else
                    "Slight noise" if level > 1.2 else "Low noise")
    if block > 1.12:
        findings.append("Strong compression blocks" if block > 1.4 else "Compression blocks")
    fading = [] if info.hdr or not colors else [text for text, found in (
        ("Greyed blacks", np.median([m.shadow.mean() for m in colors]) > 0.06),
        ("Faded reds", np.median([m.red_vividness for m in colors]) < 0.6),
        ("Color tint", np.median([np.abs(m.cast - 1).max() for m in colors]) > 0.08),
    ) if found]
    findings += fading
    shake = 0.0 if marks else _shake(info, start, length)       # a filmed screen is followed instead
    ghosts = _ghosting(info, ffmpeg.Cleanup("on" if mode != "off" else "off"), start, length, marks, view)
    if ghosts:
        findings.append("Ghosting")
    if shake > 1.0:
        findings.append("Shaky camera")
    sound = audio.measure(info) if info.audio else {"hum": False, "hiss": -120.0}
    if sound["hum"]:
        findings.append("Mains hum")
    if sound["hiss"] > -65:
        findings.append("Audio hiss")
    return {
        "findings": findings,
        "noise": round(level, 2),
        "blockiness": round(block, 2),
        "shake": round(shake, 2),
        "sound": sound,
        "settings": {
            "deinterlace": "auto",
            "ai_deinterlace": mode == "on",
            "ghosting": ghosts,
            "denoise": round(float(np.clip((level - 0.8) / 7, 0, 0.8)), 2) if level > 1.2 else 0.0,
            "deblock": round(float(np.clip((block - 1.0) * 1.2, 0.2, 0.8)), 2) if block > 1.12 else 0.0,
            "ai_denoise": round(float(np.clip(0.3 + level / 10, 0.3, 1.0)), 2),
            # Filming a screen changes all scenes alike, and that is measured much better.
            "auto_color": 0.8 if fading and not marks else 0.0,
            **({"screen_color": 1.0} if marks and not info.hdr else {}),
            "hum": sound["hum"],
            "hiss": 0.5 if sound["hiss"] > -65 else 0.0,
            "size": "1080p" if short <= 576 else "2160p" if short <= 1200 else "1x",
        },
    }
