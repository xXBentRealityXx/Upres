"""The folder beside an export that holds what is done so far, so that it can stop and carry on.

Finished pieces of the video, repaired sound and measurements go in there. ``state.json`` is only
replaced once a piece is safely on the disk, so a crash or power cut loses that piece at most.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
from pathlib import Path

import numpy as np

from . import __version__
from .components import to_disk, write_safely

_OWN = re.compile(r"state\.json|state\.part|piece-\d+\.\w+|pieces\.txt|sound-\d+\.(flac|new)|\w+\.npz|\w+\.new\.npz|finished\.\w+|hdr-\d+\.cube")
_PART = re.compile(r"part-\d{4}")   # a folder like this one for each part of an edited video


class Unfinished:
    def __init__(self, folder: Path, identity: dict, defaults: dict | None = None):
        """Carries on if the folder belongs to the same export. Otherwise it starts empty.

        ``defaults`` fills in settings that did not exist when the export was started.
        """
        self.folder = folder
        if self.folder.is_file():   # left by versions that could not carry on
            self.folder.unlink()
        self.folder.mkdir(exist_ok=True)
        identity = json.loads(json.dumps(identity))
        found = read(self.folder)
        before = found.get("identity", {})
        known = {name: value for name, value in (defaults or {}).items() if name in identity["settings"]}
        before["settings"] = {**known, **before.get("settings", {})}
        if before == identity and all((self.folder / p["file"]).is_file() for p in found["pieces"]):
            self.state = found
            keep = re.compile("|".join([r"state\.json", r"sound-\d+\.flac", r"\w+\.npz", *(re.escape(p["file"]) for p in found["pieces"])]))
        else:
            self.state = {"identity": identity, "version": __version__, "encoder": "", "complete": False, "pieces": [], "grade": None}
            keep = re.compile("(?!)")   # nothing
        for file in self.folder.iterdir():
            if _OWN.fullmatch(file.name) and not keep.fullmatch(file.name):
                file.unlink()
            elif _PART.fullmatch(file.name) and self.state is not found:
                discard(file)
        self._save()

    @property
    def frames(self) -> int:
        """Finished frames of the result."""
        return sum(p["frames"] for p in self.state["pieces"])

    @property
    def pieces(self) -> list[tuple[Path, int]]:
        return [(self.folder / p["file"], p["frames"]) for p in self.state["pieces"]]

    def add(self, piece: Path, frames: int, grade):
        to_disk(piece)
        self.state["pieces"].append({"file": piece.name, "frames": frames})
        self.state["grade"] = grade
        self._save()

    def note(self, **values):
        self.state.update(values)
        self._save()

    def _save(self):
        write_safely(self.folder / "state.json", json.dumps(self.state))

    def remember(self, name: str, make, load, save):
        """The result of ``make``, or what it made before the export was stopped."""
        path = self.folder / f"{name}.npz"
        if path.is_file():
            with contextlib.suppress(Exception), np.load(path) as data:   # measure again if it is damaged
                return load(data)
        made = make()
        new = self.folder / f"{name}.new.npz"
        np.savez(new, **save(made))
        os.replace(new, path)
        return made

    def clear(self):
        discard(self.folder)


def folder_for(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def read(folder: Path) -> dict:
    try:
        found = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        if isinstance(found, dict) and isinstance(found["pieces"], list):
            return found
    except (OSError, ValueError, KeyError):
        pass
    return {"pieces": []}


def finished_frames(folder: Path) -> int:
    """How many frames of the result are done, in this folder and those of its parts."""
    parts = sorted(folder.glob("part-????")) if folder.is_dir() else []
    return sum(p["frames"] for place in (folder, *parts) for p in read(place)["pieces"])


def discard(folder: Path):
    """Delete an unfinished export. Files that Upres did not make stay, and then so does the folder."""
    with contextlib.suppress(OSError):
        for file in folder.iterdir():
            if _OWN.fullmatch(file.name):
                with contextlib.suppress(OSError):
                    file.unlink()
            elif _PART.fullmatch(file.name) and file.is_dir():
                discard(file)
        folder.rmdir()


def is_from(folder: Path, source: str | Path, settings) -> bool:
    """Whether a folder holds an export of this video with these settings, which could carry on."""
    before = read(folder).get("identity", {})
    if "clips" in before:   # several videos joined together
        return False
    chosen, was = dataclasses.asdict(settings), before.get("settings", {})
    return bool(before) and before["source"][0] == str(source) and all(
        was.get(k, field.default) == chosen[k] for k, field in type(settings).__dataclass_fields__.items() if k not in ("device", "tile"))


def identity(info, settings, plan) -> dict:
    """What must be the same for the pieces of two runs to fit together."""
    about = os.stat(info.path)
    chosen = dataclasses.asdict(settings)
    for name in ("device", "tile"):
        del chosen[name]
    cleanup = dataclasses.astuple(plan.cleanup)
    return {"source": [str(info.path), about.st_size, about.st_mtime_ns], "settings": chosen,
            "made": [plan.width, plan.height, str(plan.fps), str(plan.output_fps), plan.net_scale, plan.work_bits, plan.output_bits,
                     *(cleanup if plan.cleanup.ai else cleanup[:-1]),   # as it was before there was AI for this
                     *([plan.canvas] if plan.canvas != (plan.width, plan.height) else [])]}
