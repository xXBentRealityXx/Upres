"""Finds the videos in files and folders that were opened together."""

from __future__ import annotations

import os
import re
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".m2ts", ".mts",
                    ".wmv", ".flv", ".vob", ".3gp", ".ogv", ".mxf", ".dv", ".divx", ".asf", ".m2v"}
LIMIT = 1000
_MADE = re.compile(r"(.+)_(?:joined_)?(?:clean|\d+(?:\.\d+)?x|\d+p)(?:_slow\dx)?(?:_hdr)?(?:_\d+)?")   # see pipeline.default_target


def _natural(text: str) -> list:
    """Sorts "episode 2" before "episode 10"."""
    return [(0, int(part), "") if part.isdecimal() else (1, 0, part) for part in re.split(r"(\d+)", text.lower())]


def find_videos(paths: list[str]) -> tuple[list[Path], int]:
    """The videos in ``paths``, looking inside folders, and how many were left out.

    Inside folders, results that Upres made from a video next to them are left out.
    """
    found: list[Path] = []
    skipped = 0
    for path in (Path(p).expanduser().resolve() for p in paths):
        if not path.is_dir():
            found.append(path)
            continue
        inside = []
        for folder, folders, files in os.walk(path):
            folders[:] = [f for f in folders if not f.startswith((".", "$")) and not f.endswith(".part")]   # unfinished exports
            videos = [Path(folder, f) for f in files if not f.startswith(".") and Path(f).suffix.lower() in VIDEO_EXTENSIONS]
            stems = {v.stem for v in videos}
            sources = [v for v in videos if not ((made := _MADE.fullmatch(v.stem)) and made[1] in stems)]
            skipped += len(videos) - len(sources)
            inside += sources
            if len(found) + len(inside) > LIMIT:
                raise ValueError(f"There are more than {LIMIT} videos in {path}. Open a smaller folder.")
        found += sorted(inside, key=lambda v: [_natural(part) for part in v.relative_to(path).parts])
    return list(dict.fromkeys(found)), skipped
