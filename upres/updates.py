"""Installs newer versions, from a file or from the releases of a GitHub repository.

Only the Windows program can do this. ``Upres.exe`` starts the installer and closes itself. The
installer waits for that, replaces the program and starts it again.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import __version__, components

# Where to look unless the user names another place, as "owner/name".
REPOSITORY = ""
API = "https://api.github.com/repos/"
_NAME = re.compile(r"Upres-Setup-\d+(\.\d+)+\.(zip|exe)", re.IGNORECASE)
_REPOSITORY = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}")
LARGEST = 2 << 30


class UpdateError(ValueError):
    pass


def _number(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def version_of(installer: Path, name: str = "") -> str:
    """The version that an installer of Upres brings, from the details that Windows shows about the file."""
    with installer.open("rb") as file:
        start, about = file.read(2), b""
        while start == b"MZ" and (block := file.read(1 << 20)):
            about = about[-4096:] + block
            if found := re.search("ProductVersion".encode("utf-16le") + rb"(?:\0\0)+((?:[0-9.]\0){5,20})", about):
                product = "ProductName".encode("utf-16le") + rb"(?:\0\0)+" + "Upres".encode("utf-16le") + rb"\0\0"
                if re.search(product, about) and re.fullmatch(r"\d+(\.\d+){1,3}", version := found[1].decode("utf-16le")):
                    return version
                break
    raise UpdateError(f"{name or installer.name} is not an installer of Upres.")


def _complete(installer: Path) -> bool:
    """Whether a file made by NSIS, as our installers are, is as long as it says."""
    with installer.open("rb") as file:
        start = file.read(1 << 20)
    at = start.find(b"\xef\xbe\xad\xdeNullsoftInst")
    if at < 4 or len(start) < at + 24:
        return False
    return installer.stat().st_size >= at - 4 + int.from_bytes(start[at + 20:at + 24], "little")


def _folder() -> Path:
    return components.data_dir() / "update"


def clean():
    """Remove installers that did their work."""
    shutil.rmtree(_folder(), ignore_errors=True)


def prepare(path: Path) -> tuple[Path, str]:
    """Copy an installer, perhaps from inside a zip file, to where it can be started. Returns it and its version."""
    if not path.is_file():
        raise UpdateError(f"{path} was not found.")
    _folder().mkdir(parents=True, exist_ok=True)
    target = _folder() / "Upres-Setup.exe"
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                inside = [f for f in archive.infolist() if _NAME.fullmatch(Path(f.filename).name) and f.filename.lower().endswith(".exe")]
                if len(inside) != 1 or inside[0].file_size > LARGEST:
                    raise UpdateError(f"There is no installer of Upres in {path.name}.")
                with archive.open(inside[0]) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out, 1 << 20)
        elif path.resolve() != target.resolve():
            shutil.copyfile(path, target)
    except (zipfile.BadZipFile, EOFError) as e:
        raise UpdateError(f"{path.name} is damaged. Download it again.") from e
    try:
        version = version_of(target, path.name)
        if not _complete(target):
            raise UpdateError(f"{path.name} is incomplete. Download it again.")
        if _number(version) <= _number(__version__):
            raise UpdateError(f"This is version {version}. You already have {__version__}.")
    except UpdateError:
        target.unlink()
        raise
    return target, version


# --- Online ---------------------------------------------------------------------------------

def _settings() -> dict:
    try:
        found = json.loads((components.data_dir() / "updates.json").read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def repository() -> str:
    return str(_settings().get("repository", REPOSITORY))


def use_repository(text: str) -> str:
    """Remember where to look: "owner/name", or the address of the page. Empty for nowhere."""
    name = re.sub(r"^(https?://)?(www\.)?github\.com/", "", text.strip(), flags=re.IGNORECASE)
    name = "/".join(name.strip("/").split("/")[:2]).removesuffix(".git")
    if name and not _REPOSITORY.fullmatch(name):
        raise UpdateError("Enter a GitHub page, such as github.com/name/upres")
    components.data_dir().mkdir(parents=True, exist_ok=True)
    components.write_safely(components.data_dir() / "updates.json", json.dumps({"repository": name}))
    return name


def _open(address: str):
    request = urllib.request.Request(address, headers={"User-Agent": "upres", "Accept": "application/vnd.github+json" if address.startswith(API) else "*/*"})
    return urllib.request.urlopen(request, timeout=30)


def newest(name: str) -> dict | None:
    """The newest release with an installer that is newer than this version, or None."""
    try:
        with _open(f"{API}{name}/releases/latest") as answer:
            release = json.loads(answer.read(4 << 20))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise UpdateError(f"No releases were found at github.com/{name}. A private page cannot be used.") from None
        raise UpdateError(f"GitHub did not answer as expected ({e.code}). Try again later.") from None
    except (OSError, ValueError) as e:
        raise UpdateError(f"GitHub could not be reached ({e}). Check your internet connection.") from None
    for file in release.get("assets", []):
        if not _NAME.fullmatch(file["name"]):
            continue
        version = re.search(r"\d+(\.\d+)+", file["name"])[0]
        if _number(version) <= _number(__version__):
            return None
        return {"version": version, "file": file["name"], "address": file["browser_download_url"], "size": file["size"],
                "digest": str(file.get("digest") or ""), "notes": str(release.get("body") or "")[:4000]}
    raise UpdateError(f"The newest release at github.com/{name} has no installer.")


def download(found: dict, progress, stop) -> Path:
    """Fetch an installer, and check that it arrived as it was published."""
    if not found["address"].startswith("https://github.com/") or not found["digest"].startswith("sha256:"):
        raise UpdateError("GitHub gave no checksum for this file, so it cannot be trusted. Download it yourself instead.")
    _folder().mkdir(parents=True, exist_ok=True)
    target, digest, done = _folder() / found["file"], hashlib.sha256(), 0
    try:
        with _open(found["address"]) as source, target.open("wb") as out:
            while block := source.read(1 << 18):
                if stop():
                    raise InterruptedError
                done += len(block)
                if done > found["size"]:
                    break
                digest.update(block)
                out.write(block)
                progress(done / found["size"])
        if done != found["size"] or digest.hexdigest() != found["digest"].removeprefix("sha256:"):
            raise UpdateError("The download is damaged. Try again.")
        return target
    except BaseException as e:
        target.unlink(missing_ok=True)
        if isinstance(e, OSError) and not isinstance(e, InterruptedError):
            raise UpdateError(f"The download stopped ({e}). Try again.") from None
        raise


class Updater:
    """What the window shows about updates. The work happens on threads of its own."""

    def __init__(self, install=None):
        self.install = install          # hands the installer to Upres.exe, which then closes
        self.lock = threading.Lock()
        self.state, self.message, self.error = "idle", "", ""      # idle, checking, downloading or ready
        self.found: dict | None = None
        self.checked, self._stop, self._ready = 0.0, threading.Event(), None

    def view(self) -> dict:
        found = self.found and {k: self.found[k] for k in ("version", "size", "notes")}
        return {"possible": self.install is not None, "version": __version__, "repository": repository(), "state": self.state,
                "message": self.message, "error": self.error, "found": found, "checked": self.checked > 0}

    def _start(self, state: str, work):
        with self.lock:
            if self.state in ("checking", "downloading"):
                return
            self.state, self.error, self.message = state, "", ""
            self._stop.clear()

        def run():
            result = "idle"
            try:
                result = work() or "idle"
            except InterruptedError:
                pass
            except UpdateError as e:
                self.error = str(e)
            except Exception as e:
                print(f"update: {type(e).__name__}: {e}", file=sys.stderr)
                self.error = str(e) or type(e).__name__
            self.state = result
        threading.Thread(target=run, daemon=True).start()

    def check(self):
        def work():
            self.found = None
            if name := repository():
                self.found = newest(name)
            self.checked = time.time()
        self._start("checking", work)

    def download(self):
        found = self.found
        if not found:
            raise UpdateError("There is nothing to download.")

        def work():
            def progress(part: float):
                self.message = f"Downloading, {int(100 * part)}%"
            file = download(found, progress, self._stop.is_set)
            self.message = "Unpacking"
            self._ready = prepare(file)[0]
            file.unlink(missing_ok=True)
            return "ready"
        self._start("downloading", work)

    def cancel(self):
        self._stop.set()

    def use(self, path: str) -> str:
        """Take an installer that the user has. Returns its version."""
        with self.lock:
            if self.state == "downloading":
                raise UpdateError("Another update is being downloaded.")
            self._ready, version = prepare(Path(path))
            self.found, self.error, self.state = {"version": version, "size": self._ready.stat().st_size, "notes": ""}, "", "ready"
        return version

    def start_install(self):
        if self.state != "ready" or not self._ready or not self._ready.is_file():
            raise UpdateError("The update is no longer there. Choose or download it again.")
        self.install(self._ready)

