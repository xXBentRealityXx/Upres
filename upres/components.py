"""The large parts that the Windows installer leaves out: the AI runtime for this graphics card, and FFmpeg.

Only the installed Windows program uses this. Everywhere else install.py does the job.
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

MANIFEST = Path(__file__).with_name("components.json")  # written by windows/build.py
MIN_DRIVER = 580  # first NVIDIA driver series that supports CUDA 13
NO_WINDOW = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # CREATE_NO_WINDOW


def to_disk(path: Path):
    """Make sure that a file is on the disk, and not only on its way there."""
    with path.open("r+b") as file:
        os.fsync(file.fileno())


def write_safely(path: Path, text: str):
    """Replace a small file. After a power cut it holds the old text or the new, never half of it."""
    new = path.with_suffix(".part")
    new.write_text(text, encoding="utf-8")
    to_disk(new)
    for attempt in range(21):
        try:
            return os.replace(new, path)
        except PermissionError:   # Windows, while a virus scanner or backup reads the old one
            if attempt == 20:
                raise
            time.sleep(0.1)


def claim(name: str):
    """A file that stays locked until the program ends, however it ends. None if another copy of Upres has it."""
    file = open(data_dir() / f"{name}.lock", "a+b")
    try:
        file.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return file
    except OSError:
        file.close()
        return None


def data_dir() -> Path:
    if override := os.environ.get("UPRES_HOME"):
        base = Path(override)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Upres"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Upres"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "upres"
    base.mkdir(parents=True, exist_ok=True)
    return base


@functools.lru_cache
def nvidia_driver() -> int:
    """Major version of the NVIDIA driver, or 0 without an NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30, stdin=subprocess.DEVNULL, **NO_WINDOW).stdout
        return int(out.strip().splitlines()[0].split(".")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0


def runtime(platform: str, driver: int) -> str:
    """The ONNX Runtime build that suits this computer."""
    if driver >= MIN_DRIVER and platform in ("win32", "linux"):
        return "cuda"
    return "directml" if platform == "win32" else "cpu"  # the macOS "cpu" build includes Core ML


def _folder(name: str) -> Path:
    """Where a component lives. The name changes with its contents, so an update never mixes versions."""
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))[name]
    version = hashlib.sha256("".join(f["sha256"] for f in files).encode()).hexdigest()[:8]
    return data_dir() / "components" / f"{name}-{version}"


def _needed() -> list[str]:
    if not MANIFEST.exists():
        return []
    kind = runtime(sys.platform, nvidia_driver())
    return [kind, *(["tensorrt"] if kind == "cuda" else []), "ffmpeg"]


def activate() -> None:
    """Make the downloaded AI runtime importable."""
    for name in _needed()[:-1]:
        path = str(_folder(name))
        if path not in sys.path:
            sys.path.insert(0, path)


def program(file: str) -> str | None:
    """Path of a downloaded program such as ffmpeg.exe."""
    if MANIFEST.exists() and (path := _folder("ffmpeg") / file).is_file():
        return str(path)
    return None


def _download(url: str, sha256: str, target: Path, report: Callable[[int], None]) -> None:
    """Fetch a file, continuing where an interrupted download stopped."""
    failures = 0
    while True:
        done = target.stat().st_size if target.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "upres", **({"Range": f"bytes={done}-"} if done else {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = response.status == 206
                done = done if resumed else 0
                expected = done + int(response.headers.get("Content-Length") or 0)
                with target.open("ab" if resumed else "wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        failures = 0
                        report(done)
                if done < expected:
                    raise ConnectionError("the connection was cut")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:  # nothing left to fetch
                break
            error = e
        except (OSError, http.client.HTTPException) as e:
            error = getattr(e, "reason", e)
        failures += 1
        if failures == 4:
            raise RuntimeError(f"The download stopped ({error}). Check your internet connection and try again. "
                               "It continues where it left off.")
        time.sleep(2 ** failures)
    digest = hashlib.sha256()
    with target.open("rb") as file:
        while chunk := file.read(1 << 22):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        target.unlink()
        raise RuntimeError(f"{target.name} arrived damaged. Try again.")


def _patiently(action: Callable, *args) -> None:
    """Virus scanners hold new files open for a moment, which makes Windows refuse to move them."""
    for wait in (0.2, 0.5, 1, 2, 4, None):
        try:
            return action(*args)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def _unpack(archive: Path, folder: Path, only: list[str] | None) -> None:
    with zipfile.ZipFile(archive) as zipped:
        if only is None:
            return zipped.extractall(folder)
        for name in only:
            with zipped.open(name) as source, (folder / Path(name).name).open("wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)


def install(on_progress: Callable[[str, int, int], None] = lambda *_: None) -> None:
    """Download whatever is missing. Reports what it is doing, bytes done, and bytes in total."""
    missing = [name for name in _needed() if not _folder(name).is_dir()]
    if not missing:
        return
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = [(name, file) for name in missing for file in manifest[name]]
    total = sum(file["size"] for _, file in files)
    root = data_dir() / "components"
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    space = 3 * total
    if shutil.disk_usage(root).free < space:
        raise RuntimeError(f"Upres needs {space / 1e9:.0f} GB of free space on drive {root.drive or root.anchor} "
                           "to set itself up. Make some room and try again.")
    before = 0
    archives: dict[str, list] = {name: [] for name in missing}
    for name, file in files:
        target = downloads / file["url"].rsplit("/", 1)[1]
        on_progress("Downloading", before, total)
        _download(file["url"], file["sha256"], target, lambda done, before=before: on_progress("Downloading", before + done, total))
        before += file["size"]
        archives[name].append((target, file.get("only")))
    for name, parts in archives.items():
        folder = _folder(name)
        unfinished = folder.with_name(folder.name + ".part")
        shutil.rmtree(unfinished, ignore_errors=True)
        unfinished.mkdir()
        for archive, only in parts:
            on_progress("Installing", total, total)
            _unpack(archive, unfinished, only)
        _patiently(os.rename, unfinished, folder)
    current = {_folder(name).name for name in _needed()}
    for old in root.iterdir():
        if old.name not in current:
            shutil.rmtree(old, ignore_errors=True)
