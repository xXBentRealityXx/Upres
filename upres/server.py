"""Local web server behind the app window. Listens on this computer only."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import __version__, audio, batch, components, edit, engine, ffmpeg, hdr, match, models, own_models, pipeline, presets, screen, soundtrack, unfinished, updates
from .analyze import analyze
from .batch import VIDEO_EXTENSIONS
from .pipeline import Cancelled, Paused, Progress, Settings, SettingsError

STATIC = Path(__file__).with_name("static")
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


class NotFound(Exception):
    pass


class Live:
    """The newest picture of an export, for watching it work.

    The export only leaves its frames here. They are made smaller and compressed when a viewer
    asks for one, on the viewer's own thread, so watching does not hold the export up.
    """

    def __init__(self):
        self._changed = threading.Condition()
        self._latest, self._over = None, False   # (number, picture, before, time)

    def put(self, picture: np.ndarray, before, time_: float):
        with self._changed:
            self._latest = (self._latest[0] + 1 if self._latest else 1, picture, before, time_)
            self._changed.notify_all()

    def end(self):
        with self._changed:
            self._over = True
            self._changed.notify_all()

    def forget(self):
        with self._changed:
            self._latest = None

    def get(self, after: int, width: int, wait: float = 5) -> tuple[dict, bytes]:
        """A picture newer than number ``after`` as two JPEGs, original first, or nothing if none came in time."""
        ready = lambda: self._latest is not None and self._latest[0] > after  # noqa: E731
        with self._changed:
            self._changed.wait_for(lambda: ready() or self._over, wait)
            if not ready():
                return {"X-Over": int(self._over)}, b""
            number, picture, before, time_ = self._latest
        images = [pipeline.encode_jpeg(p, max(width, 16)) for p in (before(), picture)]
        return {"X-Number": number, "X-Time": round(time_, 4), "X-Split": len(images[0]),
                "X-Width": picture.shape[1], "X-Height": picture.shape[0]}, b"".join(images)


class Job:
    """One export in the queue."""

    def __init__(self, id_: str, path: str, settings: Settings, target: Path, *, info: ffmpeg.VideoInfo | None = None,
                 find_screen: bool = False, suggest: bool = False, more: list[tuple[str, Settings]] | None = None):
        """``more`` are videos to join to the end of the first one."""
        self.id, self.path, self.settings, self.target = id_, path, settings, target
        self.more, self.clips = more or [], []
        self.info = info   # videos opened together are only examined when it is their turn
        self.find_screen, self.suggest = find_screen, suggest
        self.state = "waiting"  # waiting, running, done, failed, cancelled
        self.error = ""
        self.progress = Progress("Waiting")
        self.cancel, self.pause = threading.Event(), threading.Event()
        self.thumbnail: bytes | None = None
        self.live = Live()

    def view(self) -> dict:
        p = self.progress
        return {"id": self.id, "path": self.path, "source": Path(self.path).name, "joined": len(self.more), "target": str(self.target),
                "name": self.target.name, "state": self.state, "error": self.error, "message": p.message,
                "done": p.done, "total": p.total, "fps": round(p.fps, 2), "eta": p.eta,
                "steps": [[name, round(1000 * seconds, 1)] for name, seconds in p.steps],
                "pausing": self.state == "running" and self.pause.is_set(), "thumbnail": self.thumbnail is not None}

    def model_ids(self) -> set[str]:
        every = [self.settings, *(settings for _, settings in self.more)]
        return {s.model for s in every} | {own["model"] for s in every for _, _, own in json.loads(s.parts or "[]") if "model" in own}

    @property
    def started(self) -> bool:
        """Whether part of it is already done."""
        return self.finished_frames > 0

    @property
    def finished_frames(self) -> int:
        return unfinished.finished_frames(unfinished.folder_for(self.target))

    def to_carry_on(self) -> dict:
        return {"path": self.path, "settings": dataclasses.asdict(self.settings), "target": str(self.target),
                "more": [[path, dataclasses.asdict(settings)] for path, settings in self.more],
                "find_screen": self.find_screen, "suggest": self.suggest, "error": self.error if self.state == "failed" else ""}

    def prepare(self):
        """Look at the videos, and settle what depends on them."""
        self.progress = Progress("Opening")
        self.info, self.settings = self._examine(self.path, self.settings, self.info)
        clips = [self._examine(path, settings) for path, settings in self.more]
        self.more = [(path, settings) for (path, _), (_, settings) in zip(self.more, clips)]
        self.clips = [edit.Clip(self.info, self.settings), *(edit.Clip(*c) for c in clips)]
        self.find_screen = self.suggest = False   # done, also if it carries on later

    def _examine(self, path: str, settings: Settings, info: ffmpeg.VideoInfo | None = None) -> tuple[ffmpeg.VideoInfo, Settings]:
        if info:
            return info, settings
        if self.cancel.is_set():
            raise Cancelled
        original = ffmpeg.probe(path)
        # The colors of a filmed screen can only be repaired in standard video.
        changes: dict = {"hdr": "standard"} if original.hdr and (self.find_screen or settings.screen_color or settings.match) else {}
        info = pipeline.opened(original, dataclasses.replace(settings, **changes))
        if info.hdr:
            changes |= dict.fromkeys(STANDARD_ONLY, 0.0) | {"hdr": "off", "match": ""}
        if self.find_screen:
            self.progress = Progress("Looking for the screen")
            marks = screen.find(info, info.duration / 3)
            if marks is None:
                raise SettingsError("No screen was found. Open this video by itself to place the corners.")
            changes["corners"] = str(marks)
        if self.suggest:
            self.progress = Progress("Choosing settings")
            found = analyze(info, changes.get("corners", settings.corners), settings.shape)["settings"]
            changes = {k: v for k, v in found.items() if k != "size"} | changes
        if settings.follow and changes.get("corners", settings.corners):
            changes["stabilize"] = 0.0
        if info.hdr and settings.parts:     # the same goes for scenes with their own settings
            changes["parts"] = json.dumps([[a, b, {k: v for k, v in own.items() if k not in STANDARD_ONLY}] for a, b, own in json.loads(settings.parts)])
        return original, Settings.parse(dataclasses.asdict(settings) | changes)


# What is done to one video, rather than to all that are exported together.
EDITS = ("turn", "crop", "start", "end", "parts", "sound")

# Not possible for HDR video.
STANDARD_ONLY = ("auto_color", "blacks", "reds", "brightness", "contrast", "saturation", "warmth", "faces", "banding", "screen_color", "match", "edges")


class Preview:
    """A before/after comparison: one frame, a short clip, or one frame by several models."""

    def __init__(self, id_: str):
        self.id = id_
        self.state, self.message, self.error = "running", "Starting", ""
        self.cancel = threading.Event()
        self.files: dict[str, tuple[str, bytes]] = {}
        self.size = (0, 0)
        self.models: list[dict] = []
        self.found: object = None
        self.hybrid = False          # an HDR clip uses hybrid log-gamma instead of PQ

    def view(self) -> dict:
        return {"id": self.id, "state": self.state, "message": self.message, "error": self.error,
                "width": self.size[0], "height": self.size[1], "files": list(self.files),
                "models": self.models, "found": self.found, "hybrid": self.hybrid}


class App:
    def __init__(self):
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.media: dict[str, ffmpeg.VideoInfo] = {}
        self.uploaded: set[str] = set()
        self.jobs: dict[str, Job] = {}
        self.previews: dict[str, Preview] = {}   # the latest "picture" and "sound"
        self.wake = threading.Condition(self.lock)
        self.play, self.show = play, show_in_folder
        self.updater = updates.Updater()
        self.pictures: tuple[object, list] = None, []    # good pictures that were matched, and for which video
        # Closing the console window skips normal cleanup, so clear what old sessions left.
        for old in Path(tempfile.gettempdir()).glob("upres-*"):
            with contextlib.suppress(OSError):
                if old.is_dir() and time.time() - old.stat().st_mtime > 3 * 86400:
                    shutil.rmtree(old, ignore_errors=True)
        self.scratch = Path(tempfile.mkdtemp(prefix="upres-"))
        self.paused = False
        # A second copy of Upres must not carry on with the same exports.
        self._claim = components.claim("queue")
        self._restore()
        threading.Thread(target=self._work, daemon=True).start()

    def close(self, wait: float = 0):
        """Stop everything, giving a running export up to `wait` seconds to keep what it has done."""
        with self.lock:
            self.paused = True
            self._remember()
            for job in self.jobs.values():
                # Copies of uploaded videos are about to be deleted, so those cannot carry on.
                (job.cancel if self._is_copy(job) else job.pause).set()
            for preview in self.previews.values():
                preview.cancel.set()
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and any(j.state == "running" for j in self.jobs.values()):
            time.sleep(0.05)
        shutil.rmtree(self.scratch, ignore_errors=True)

    # --- carrying on after a restart ---

    def _is_copy(self, job: Job) -> bool:
        return Path(job.path).is_relative_to(self.scratch)

    def _remember(self):
        """Save the exports that are not finished. Call it with the lock."""
        if self._claim:
            jobs = [j.to_carry_on() for j in self.jobs.values()
                    if not self._is_copy(j) and (j.state in ("waiting", "running") or j.state == "failed" and j.started)]
            with contextlib.suppress(OSError):   # exports matter more than remembering them
                components.write_safely(components.data_dir() / "queue.json", json.dumps(jobs))

    def _restore(self):
        """Bring back what was not finished, paused, so that starting Upres does not start work by itself."""
        try:
            saved = json.loads((components.data_dir() / "queue.json").read_text(encoding="utf-8")) if self._claim else []
        except (OSError, ValueError):
            return
        for entry in saved if isinstance(saved, list) else []:
            try:
                job = Job(f"j{next(self.ids)}", str(entry["path"]), Settings.parse(entry["settings"]), Path(entry["target"]),
                          find_screen=bool(entry["find_screen"]), suggest=bool(entry["suggest"]),
                          more=[(str(path), Settings.parse(settings)) for path, settings in entry.get("more", [])])
                job.error = str(entry["error"])
                state = unfinished.read(unfinished.folder_for(job.target))
                job.progress = Progress("Paused", job.finished_frames, int(state.get("total", 0)))
            except (KeyError, TypeError, ValueError):   # saved by a version that is too different
                continue
            job.state = "failed" if job.error else "waiting"
            self.jobs[job.id] = job
            self.paused |= job.state == "waiting"

    def pause(self):
        """Stop working and free the graphics card. The running export keeps what it has done."""
        with self.lock:
            self.paused = True
            for job in self.jobs.values():
                if job.state == "running":
                    job.pause.set()

    def resume(self):
        with self.wake:
            self.paused = False
            self.wake.notify()

    # --- media ---

    def open(self, path: str, uploaded: bool = False) -> dict:
        info = ffmpeg.probe(str(Path(path).expanduser().resolve()))
        with self.lock:
            id_ = f"m{next(self.ids)}"
            self.media[id_] = info
            if uploaded:
                self.uploaded.add(id_)
        folder = Path.home() / ("Movies" if sys.platform == "darwin" else "Videos") / "Upres" if uploaded \
            else Path(info.path).parent
        return {"id": id_, "path": info.path, "name": Path(info.path).name, "width": info.width, "height": info.height,
                "display_width": info.display_width, "display_height": info.display_height,
                "fps": float(info.fps), "duration": info.duration, "codec": info.codec, "bits": info.bits,
                "hdr": info.hdr, "audio": len(info.audio), "folder": str(folder)}

    def find(self, id_: str) -> ffmpeg.VideoInfo:
        try:
            return self.media[id_]
        except KeyError:
            raise NotFound("This video is no longer open. Open it again.") from None

    def framed(self, id_: str, turn: int, crop: str, standard: bool = False) -> ffmpeg.VideoInfo:
        return ffmpeg.framed(self.find(id_), turn, crop, standard)

    def screen(self, id_: str, position: float, corners: str, shape: str, turn: int = 0, crop: str = "", standard: bool = False) -> dict:
        """Find a filmed screen, or check corners placed by hand. Also says how large it is when flattened."""
        info, found = self.framed(id_, turn, crop, standard), True
        if corners:
            try:
                marks = screen.Marks.parse(corners)
            except ValueError as e:
                raise SettingsError(str(e)) from None
        else:
            marks = screen.find(info, position)
            found = marks is not None
            marks = marks or screen.Marks(np.array([[.15, .15], [.85, .15], [.85, .85], [.15, .85]]), position)
        flat = screen.flat_info(info, str(marks), shape)
        return {"corners": str(marks), "found": found, "width": flat.width, "height": flat.height}

    # --- exports ---

    def add_job(self, media: str, settings: Settings, folder: str) -> Job:
        info = self.find(media)
        pipeline.output_size(info, settings)  # reject impossible sizes now, not when the queue gets there
        return self._queue(info.path, settings, folder, info=info)

    def add_batch(self, paths: list[str], settings: dict, folder: str, corners: dict[str, str], filmed: bool, suggest: bool,
                  edits: dict[str, dict] | None = None, join: bool = False) -> list[Job]:
        """Export several videos with the same settings.

        If they were ``filmed`` off a screen, it is looked for in every video that has no ``corners``.
        ``edits`` holds what is cut, cropped and turned in each video. With ``join`` they become one.
        """
        plain = settings | {"corners": "", "start": 0.0, "end": 0.0, "parts": "", "turn": 0, "crop": "", "sound": ""}
        own = {path: {k: v for k, v in dict(changes).items() if k in EDITS} for path, changes in (edits or {}).items()}
        each = [(path, Settings.parse(plain | own.get(path, {}) | {"corners": corners.get(path, "") if filmed else ""})) for path in paths]
        if join:
            (path, chosen), *more = each
            return [self._queue(path, chosen, folder, find_screen=filmed and not all(s.corners for _, s in each), suggest=suggest, more=more)]
        return [self._queue(path, chosen, folder, find_screen=filmed and not chosen.corners, suggest=suggest)
                for path, chosen in each]

    def _queue(self, path: str, settings: Settings, folder: str, **options) -> Job:
        directory = Path(folder).expanduser() if folder else Path(path).parent
        if not directory.is_absolute():
            raise SettingsError("Enter the full path of the folder to save in")
        with self.wake:
            taken = {j.target for j in self.jobs.values() if j.state in ("waiting", "running", "failed")}
            target = first = pipeline.default_target(path, settings, directory, bool(options.get("more")))
            for number in itertools.count(2):
                if target not in taken and not target.exists():
                    break
                target = first.with_name(f"{first.stem}_{number}{first.suffix}")
            job = Job(f"j{next(self.ids)}", path, settings, target, **options)
            self.jobs[job.id] = job
            self._remember()
            self.wake.notify()
        return job

    def remove_model(self, id_: str):
        with self.lock:
            if any(id_ in j.model_ids() and (j.state in ("waiting", "running") or j.state == "failed" and j.started)
                   for j in self.jobs.values()):
                raise SettingsError("An export that is not finished uses this model. Remove the export first.")
            own_models.remove(id_)
        engine.forget_networks()

    def clear(self, finished: bool):
        """Remove finished exports from the list, or cancel all others."""
        with self.lock:
            for job in list(self.jobs.values()):
                if job.state in ("waiting", "running"):
                    if not finished:
                        self._cancel(job)
                elif finished and not (job.state == "failed" and job.started):   # those can still carry on
                    del self.jobs[job.id]
            self._settle()

    def cancel(self, job: Job):
        with self.lock:
            self._cancel(job)
            self._settle()

    def _cancel(self, job: Job):
        job.cancel.set()
        if job.state == "waiting":
            job.state = "cancelled"
            job.live.end()
            unfinished.discard(unfinished.folder_for(job.target))

    def remove(self, job: Job):
        with self.lock:
            if job.state in ("waiting", "running"):
                raise NotFound("Not found")
            self.jobs.pop(job.id, None)
            if job.state == "failed":
                unfinished.discard(unfinished.folder_for(job.target))
            self._settle()

    def retry(self, job: Job):
        """Run a failed export again. It carries on from what it had done."""
        with self.wake:
            if job.state != "failed":
                raise NotFound("Not found")
            job.state, job.error, job.info, job.live = "waiting", "", None, Live()
            job.progress = dataclasses.replace(job.progress, message="Waiting")
            self._settle()
            self.wake.notify()

    def _settle(self):
        """After the list changed. Without anything to resume, new exports must not find themselves paused."""
        self.paused &= any(j.state in ("waiting", "running") for j in self.jobs.values())
        self._remember()

    def _work(self):
        while True:
            with self.wake:
                while self.paused or not (job := next((j for j in self.jobs.values() if j.state == "waiting"), None)):
                    self.wake.wait()
                job.state = "running"
                job.pause.clear()
                for other in self.jobs.values():
                    other.live.forget()
            drawn = 0.0

            def frame(picture: np.ndarray, before, time_: float, job=job):
                nonlocal drawn
                job.live.put(picture, before, time_)
                if time.monotonic() - drawn >= 0.5:
                    drawn = time.monotonic()
                    job.thumbnail = pipeline.encode_jpeg(picture, max(1, round(90 * picture.shape[1] / picture.shape[0])))

            def progress(p: Progress, job=job):
                job.progress = dataclasses.replace(p)

            try:
                job.prepare()
                with self.lock:
                    self._remember()
                pipeline.process(job.clips, job.target, on_progress=progress,
                                 on_frame=frame, cancel=job.cancel, pause=job.pause)
                if job.progress.steps:
                    print(f"{job.target.name}: {pipeline.describe(job.progress.steps)}", file=sys.stderr)    # ends up in the log
                state = "done"
            except Cancelled:
                state = "cancelled"
            except Paused:
                state = "waiting"
            except Exception as e:
                traceback.print_exc()
                job.error, state = str(e) or type(e).__name__, "failed"
            if state == "waiting":
                engine.forget_networks()   # another program may want the graphics card's memory
                job.progress = Progress("Paused", job.finished_frames, job.progress.total)
            else:
                job.live.end()
            with self.lock:
                job.state = state
                if state == "waiting" and job.cancel.is_set():   # cancelled while it was pausing
                    self._cancel(job)
                self._settle()

    # --- previews ---

    def start_preview(self, media: str, settings: Settings, position: float, seconds: float,
                      sound: bool = False, hdr: str = "") -> Preview:
        """``hdr`` is a codec that the window can show HDR video with, if it should."""
        info, settings = self.find(media), edit.at(settings, position)
        kind = "sound" if sound else "picture"
        with self.lock:
            if kind in self.previews:
                self.previews[kind].cancel.set()
            preview = self.previews[kind] = Preview(f"p{next(self.ids)}")
        work = self._listen if sound else self._preview
        if hdr and (hdr not in ("av1", "h265") or settings.hdr not in pipeline.hdr.PEAKS and not pipeline.opened(info, settings).hdr):
            hdr = ""
        more = () if sound else (hdr,)
        threading.Thread(target=self._guard, args=(work, preview, info, settings, position, seconds, *more),
                         daemon=True).start()
        return preview

    def find_scenes(self, media: str) -> Preview:
        """Look for the cuts of a whole video, which takes a while."""
        info = self.find(media)
        with self.lock:
            if "scenes" in self.previews:
                self.previews["scenes"].cancel.set()
            preview = self.previews["scenes"] = Preview(f"p{next(self.ids)}")

        def look(preview: Preview):
            def progress(done: float):
                if preview.cancel.is_set():
                    raise Cancelled
                preview.message = f"Looking for scenes, {int(100 * done)}%"

            progress(0)
            preview.found = edit.find_cuts(info, progress)

        threading.Thread(target=self._guard, args=(look, preview), daemon=True).start()
        return preview

    def compare(self, media: str, settings: Settings, position: float, names: list[str]) -> Preview:
        """The same frame by several models, one after the other."""
        info, settings = self.find(media), edit.at(settings, position)
        if not 2 <= len(names) <= 4 or len(set(names)) < len(names) or not set(names) <= set(models.available()):
            raise SettingsError("Choose two to four models")
        with self.lock:
            if "picture" in self.previews:
                self.previews["picture"].cancel.set()
            preview = self.previews["picture"] = Preview(f"p{next(self.ids)}")
        preview.models = [{"id": name, "fps": 0.0, "error": ""} for name in names]
        threading.Thread(target=self._guard, args=(self._compare, preview, info, settings, position), daemon=True).start()
        return preview

    def _compare(self, preview: Preview, info, settings: Settings, position: float):
        for number, entry in enumerate(preview.models, 1):
            name, start = models.find(entry["id"]).name, f"{number} of {len(preview.models)}"

            def message(text: str, name=name, start=start):
                if preview.cancel.is_set():
                    raise Cancelled
                preview.message = f"{name}, {start}: {text}"

            message("Processing frame")
            try:
                timing: dict = {}
                before, after = pipeline.preview_frame(info, position, dataclasses.replace(settings, model=entry["id"]), message, timing)
                entry["fps"] = round(timing["fps"], 2)
                preview.size = (after.shape[1], after.shape[0])
                preview.files.setdefault("before", ("image/png", pipeline.encode_png(before)))
                preview.files[entry["id"]] = ("image/png", pipeline.encode_png(after))
            except Cancelled:
                raise
            except Exception as e:  # the others may still work
                traceback.print_exc()
                entry["error"] = str(e) or type(e).__name__
            if preview.cancel.is_set():
                raise Cancelled
        if "before" not in preview.files:
            raise SettingsError(preview.models[0]["error"])

    def find_sound(self, media: str, path: str) -> Preview:
        """Line up a better recording of the same sound with a video."""
        info, path = self.find(media), str(Path(path).expanduser().resolve())
        if not Path(path).is_file():
            raise SettingsError(f"File not found: {path}")
        with self.lock:
            if "scenes" in self.previews:
                self.previews["scenes"].cancel.set()
            preview = self.previews["scenes"] = Preview(f"p{next(self.ids)}")

        def look(preview: Preview):
            try:
                track = soundtrack.find(info, path, lambda m: setattr(preview, "message", m), preview.cancel.is_set)
            except InterruptedError:
                raise Cancelled from None
            preview.found = {"sound": str(track), "name": Path(path).name, "covers": round(sum(p.end - p.start for p in track.pieces), 1)}

        threading.Thread(target=self._guard, args=(look, preview), daemon=True).start()
        return preview

    def match(self, media: str, path: str, settings: Settings, position: float, more: bool) -> Preview:
        """Match the colors to a good picture. With ``more``, those that were matched before count as well."""
        info, settings = self.find(media), edit.at(settings, position)
        try:
            picture = match.read(path)
        except match.MatchError as e:
            raise SettingsError(str(e)) from None

        def find(preview: Preview):
            pairs, time_ = pipeline.match_picture(info, settings, picture, position, lambda m: setattr(preview, "message", m), preview.cancel.is_set)
            return [pairs], time_

        return self._match(media, settings, find, more)

    def match_trailer(self, media: str, path: str, settings: Settings, position: float) -> Preview:
        """Match the colors to all scenes that a good video shares with this one. Its file is deleted afterwards."""
        info, settings = self.find(media), edit.at(settings, position)

        def find(preview: Preview):
            try:
                pairs, times = pipeline.match_video(info, settings, path, lambda m: setattr(preview, "message", m), preview.cancel.is_set)
            finally:
                shutil.rmtree(Path(path).parent, ignore_errors=True)
            return [[p] for p in pairs], min(times, key=lambda t: abs(t - position))

        return self._match(media, settings, find, more=False)

    def _match(self, media: str, settings: Settings, find, more: bool) -> Preview:
        # What was compared before is of use only if the video still looks the same.
        look = (media, settings.corners, settings.shape, settings.follow, settings.screen_color, settings.room_light, settings.turn, settings.crop)
        with self.lock:
            if "picture" in self.previews:
                self.previews["picture"].cancel.set()
            preview = self.previews["picture"] = Preview(f"p{next(self.ids)}")

        def work(preview: Preview):
            scenes, time_ = find(preview)
            preview.message = "Measuring the colors"
            known = [*self.pictures[1], *scenes] if more and self.pictures[0] == look else scenes
            found = str(match.fit([p for each in known for p in each]))
            if preview.cancel.is_set():
                raise Cancelled
            self.pictures = look, known
            preview.found = {"match": found, "time": time_, "pictures": len(known)}

        threading.Thread(target=self._guard, args=(work, preview), daemon=True).start()
        return preview

    def _guard(self, work, preview: Preview, *args):
        try:
            work(preview, *args)
            preview.state = "done"
        except Cancelled:
            preview.state = "cancelled"
        except Exception as e:
            traceback.print_exc()
            preview.error, preview.state = str(e) or type(e).__name__, "failed"

    def _listen(self, preview: Preview, info, settings: Settings, position: float, seconds: float):
        """The sound around ``position``, before and after repair."""
        if not info.audio:
            raise SettingsError("This video has no sound")
        preview.message = "Cleaning audio"
        start = max(0.0, min(position, info.duration - seconds))
        chosen = audio.Repair(settings.hiss, settings.hum, settings.level, settings.echo)
        for name, repair in (("before", audio.Repair()), ("after", chosen)):
            target, swapped = self.scratch / f"{preview.id}-{name}.flac", self.scratch / f"{preview.id}-other.flac"
            try:
                source, begin = info, start
                if settings.sound and name == "after":
                    source, begin = soundtrack.write(info, soundtrack.Soundtrack.parse(settings.sound), swapped, start=start,
                                                     duration=min(seconds, info.duration - start), stop=preview.cancel.is_set), 0.0
                audio.clean(source, 0, repair, target, start=begin, duration=seconds, stop=preview.cancel.is_set)
                preview.files[name] = ("audio/flac", target.read_bytes())
            except InterruptedError:
                raise Cancelled from None
            finally:
                target.unlink(missing_ok=True)
                swapped.unlink(missing_ok=True)

    def _preview(self, preview: Preview, info, settings: Settings, position: float, seconds: float, codec: str = ""):
        peak = hdr.PEAKS.get(settings.hdr, hdr.PAPER)

        def message(text: str):
            preview.message = text

        if seconds:
            start = max(0.0, min(position, info.duration - min(seconds, info.duration)))
            settings = dataclasses.replace(settings, start=start, end=min(info.duration, start + seconds))

            def progress(p: Progress):
                message(f"Rendering clip, {p.done} of {p.total} frames" if p.done else p.message)

            target = self.scratch / f"{preview.id}.{'mov' if codec else 'mp4'}"
            bright = self.scratch / f"{preview.id}-hdr.mp4"
            try:
                pipeline.process(info, target, settings, on_progress=progress, cancel=preview.cancel, compare="ffv1" if codec else "h264")
                preview.size = pipeline.output_size(info, settings)
                if codec:
                    message("Preparing HDR")
                    if not ffmpeg.hdr_comparison(target, bright, info, codec, peak, preview.cancel.is_set):
                        raise Cancelled
                    preview.hybrid = info.color_transfer == "arib-std-b67"
                preview.files["clip"] = ("video/mp4", (bright if codec else target).read_bytes())
            finally:
                for path in (target, bright):
                    path.unlink(missing_ok=True)
        else:
            message("Processing frame")
            before, after = pipeline.preview_frame(info, position, settings, message)
            preview.size = (after.shape[1], after.shape[0])
            if codec:
                pictures = pipeline.encode_hdr_png(before, info), pipeline.encode_hdr_png(after, info, peak)
            else:
                pictures = pipeline.encode_png(before), pipeline.encode_png(after)
            for name, picture in zip(("before", "after"), pictures):
                preview.files[name] = ("image/png", picture)


def browse(path: str) -> dict:
    """List folders and videos, for the in-app file picker."""
    home = Path.home()
    if sys.platform == "win32":
        places = [Path(f"{letter}:\\") for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{letter}:\\")]
    else:
        places = [Path("/")]
    places = [p for p in (home, home / "Videos", home / "Movies", home / "Downloads", home / "Desktop") if p.is_dir()] \
        + places
    folder = Path(path).expanduser() if path else next((p for p in places[1:3] if p.name in ("Videos", "Movies")), home)
    if folder.is_file():
        folder = folder.parent
    if not folder.is_dir():
        raise NotFound(f"Folder not found: {folder}")
    folder = folder.resolve()
    folders, files = [], []
    try:
        entries = list(os.scandir(folder))
    except PermissionError:
        raise NotFound(f"You do not have permission to open {folder}") from None
    for entry in entries:
        try:
            if entry.name.startswith((".", "$")):
                continue
            if entry.is_dir():
                folders.append({"name": entry.name, "path": entry.path})
            elif Path(entry.name).suffix.lower() in VIDEO_EXTENSIONS:
                files.append({"name": entry.name, "path": entry.path, "size": entry.stat().st_size})
        except OSError:
            continue
    by_name = lambda e: e["name"].lower()  # noqa: E731
    return {"path": str(folder), "parent": str(folder.parent) if folder.parent != folder else None,
            "folders": sorted(folders, key=by_name), "files": sorted(files, key=by_name),
            "places": [{"name": p.name or str(p), "path": str(p)} for p in places]}


def show_in_folder(path: Path):
    if sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)], stderr=subprocess.DEVNULL)


def play(path: Path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], stderr=subprocess.DEVNULL)


def list_models() -> list[dict]:
    return [{"id": m.id, "name": m.name, "summary": m.summary, "scale": m.scale, "heavy": m.heavy,
             "ready": models.weights_ready(m), "megabytes": m.megabytes, "denoise": m.weak_denoise is not None, "own": m.own}
            for m in models.available().values()]


def describe() -> dict:
    return {
        "version": __version__,
        "devices": engine.available_devices(),
        "problem": engine.device_problem(),
        "models": list_models(),
        "codecs": [{"id": c.id, "name": c.name, "extension": c.extension,
                    "hardware": ffmpeg.choose_encoder(c, True) != c.software} for c in ffmpeg.CODECS.values()],
        "extras": {name: {"ready": models.downloaded(*files), "megabytes": sum(f.megabytes for f in files)}
                   for name, files in (("faces", (models.FACES, models.FACE_FINDER)),
                                       ("frames", (models.INTERPOLATION,)), ("lines", (models.LINES,)))},
        "per_scene": edit.PER_SCENE,
        "defaults": dataclasses.asdict(Settings()),
        "presets": presets.everything(),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    app: App

    def log_message(self, *_args):
        pass

    def _send(self, body: bytes, kind: str, status: int = 200, headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200):
        self._send(json.dumps(data).encode(), "application/json", status)

    def _trusted(self) -> bool:
        """Block other websites from reaching this server through the user's browser.

        The Host check defeats DNS rebinding. The custom header cannot be sent across
        origins without a CORS preflight, which this server never grants.
        """
        host = urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        return self.command == "GET" or self.headers.get("X-Upres") == "1"

    def _handle(self):
        url = urllib.parse.urlsplit(self.path)
        query = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
        try:
            if not self._trusted():
                self.close_connection = True
                return self._json({"error": "Request refused"}, HTTPStatus.FORBIDDEN)
            if self.command == "GET":
                self._get(parts, query)
            else:
                self._post(parts, query)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except NotFound as e:
            self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)
        except (SettingsError, ffmpeg.FFmpegError, own_models.ModelError, updates.UpdateError) as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except (KeyError, ValueError, TypeError) as e:
            self._json({"error": f"Invalid request: {e}"}, HTTPStatus.BAD_REQUEST)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": str(e) or type(e).__name__}, HTTPStatus.INTERNAL_SERVER_ERROR)

    do_GET = do_POST = _handle

    def _get(self, parts: list[str], query: dict):
        match parts:
            case []:
                self._send((STATIC / "index.html").read_bytes(), CONTENT_TYPES[".html"])
            case ["static", name] if (STATIC / name).is_file() and name == Path(name).name:
                self._send((STATIC / name).read_bytes(), CONTENT_TYPES.get(Path(name).suffix, "text/plain"))
            case ["api", "state"]:
                self._json(describe())
            case ["api", "update"]:
                self._json(self.app.updater.view())
            case ["api", "browse"]:
                self._json(browse(query.get("path", "")))
            case ["api", "still"]:
                info = self.app.framed(query["id"], int(query.get("turn", 0)), query.get("crop", ""), query.get("standard") == "1")
                self._send(ffmpeg.still(info, float(query["t"])), "image/jpeg")
            case ["api", "preview", id_, *rest]:
                preview = next((p for p in list(self.app.previews.values()) if p.id == id_), None)
                if not preview:
                    raise NotFound("This preview was replaced by a newer one")
                if not rest:
                    return self._json(preview.view())
                if rest[0] not in preview.files:
                    raise NotFound("Preview not ready")
                kind, body = preview.files[rest[0]]
                self._send(body, kind)
            case ["api", "jobs"]:
                self._json([j.view() | {"paused": self.app.paused and j.state in ("waiting", "running")}
                            for j in list(self.app.jobs.values())])
            case ["api", "jobs", id_, "thumbnail"] if (job := self.app.jobs.get(id_)) and job.thumbnail:
                self._send(job.thumbnail, "image/jpeg")
            case ["api", "jobs", id_, "live"] if job := self.app.jobs.get(id_):
                headers, body = job.live.get(int(query.get("after", 0)), int(query["width"]))
                self._send(body, "application/octet-stream", headers=headers)
            case _:
                raise NotFound("Not found")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1 << 20:
            self.close_connection = True
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected an object")
        return data

    def _post(self, parts: list[str], query: dict):
        app = self.app
        if parts == ["api", "upload"]:
            return self._json(self._upload(query["name"], lambda path: self.app.open(path, uploaded=True)))
        if parts == ["api", "match"]:
            return self._json(self._upload(query["name"], lambda path: app.match(
                query["id"], path, Settings.parse(json.loads(query["settings"])), float(query["time"]), query.get("more") == "1").view(),
                keep=False, limit=match.LARGEST_FILE))
        if parts == ["api", "match", "trailer"]:
            return self._json(self._upload(query["name"], lambda path: app.match_trailer(
                query["id"], path, Settings.parse(json.loads(query["settings"])), float(query["time"])).view(), limit=match.LARGEST_VIDEO))
        if parts == ["api", "sound", "upload"]:
            return self._json(self._upload(query["name"], lambda path: app.find_sound(query["id"], path).view()))
        if parts == ["api", "models", "add"]:
            return self._json(self._upload(query["name"], self._add_model, keep=False, limit=own_models.LARGEST))
        data = self._body()
        match parts:
            case ["api", "open"]:
                self._json(app.open(str(data["path"])))
            case ["api", "analyze"]:
                self._json(analyze(app.framed(data["id"], int(data.get("turn", 0)), str(data.get("crop", "")), bool(data.get("standard"))), str(data.get("corners", "")),
                                   str(data.get("shape", "auto")), float(data.get("start", 0)), float(data.get("end", 0))))
            case ["api", "screen"]:
                self._json(app.screen(data["id"], float(data["time"]), str(data.get("corners", "")),
                                      str(data.get("shape", "auto")), int(data.get("turn", 0)), str(data.get("crop", "")), bool(data.get("standard"))))
            case ["api", "update", action]:
                match action:
                    case "repository":
                        updates.use_repository(str(data["repository"]))
                    case "check" | "download" | "cancel":
                        getattr(app.updater, action)()
                    case "use":
                        app.updater.use(str(data["path"]))
                    case "install":
                        app.updater.start_install()
                    case _:
                        raise NotFound("Not found")
                self._json(app.updater.view())
            case ["api", "sound"]:
                self._json(app.find_sound(data["id"], str(data["path"])).view())
            case ["api", "bars"]:
                self._json({"crop": edit.find_bars(app.framed(data["id"], int(data.get("turn", 0)), ""))})
            case ["api", "scenes"]:
                self._json(app.find_scenes(data["id"]).view())
            case ["api", "preview"]:
                seconds = min(max(float(data.get("seconds", 0)), 0), 30)
                self._json(app.start_preview(data["id"], Settings.parse(data["settings"]),
                                             float(data["time"]), seconds, bool(data.get("sound")), str(data.get("hdr", ""))).view())
            case ["api", "preview", "cancel"]:
                for kind in ("picture", "scenes"):
                    if kind in app.previews:
                        app.previews[kind].cancel.set()
                self._json({})
            case ["api", "compare"]:
                self._json(app.compare(data["id"], Settings.parse(data["settings"]), float(data["time"]),
                                       [str(m) for m in data["models"]]).view())
            case ["api", "videos"]:
                found, skipped = batch.find_videos([str(p) for p in data["paths"]])
                self._json({"videos": [{"path": str(p), "name": p.name} for p in found], "skipped": skipped})
            case ["api", "models", "remove"]:
                app.remove_model(str(data["id"]))
                self._json({"models": list_models()})
            case ["api", "presets"]:
                presets.save(str(data["name"]), dict(data["settings"]), bool(data.get("screen")))
                self._json(presets.everything())
            case ["api", "presets", "delete"]:
                presets.delete(str(data["name"]))
                self._json(presets.everything())
            case ["api", "jobs", "batch"]:
                jobs = app.add_batch([str(p) for p in data["paths"]], dict(data["settings"]), str(data.get("folder", "")),
                                     dict(data.get("corners") or {}), bool(data.get("filmed")), bool(data.get("suggest")),
                                     dict(data.get("edits") or {}), bool(data.get("join")))
                self._json([j.view() for j in jobs])
            case ["api", "jobs", "clear"]:
                app.clear(bool(data.get("finished")))
                self._json({})
            case ["api", "jobs", ("pause" | "resume") as action]:
                getattr(app, action)()
                self._json({})
            case ["api", "jobs"]:
                self._json(app.add_job(data["id"], Settings.parse(data["settings"]), str(data.get("folder", ""))).view())
            case ["api", "jobs", id_, action] if job := app.jobs.get(id_):
                if action in ("cancel", "remove", "retry"):
                    getattr(app, action)(job)
                elif action in ("play", "show") and job.state == "done" and job.target.exists():
                    getattr(app, action)(job.target)
                else:
                    raise NotFound("The file has been moved or deleted" if action in ("play", "show") else "Not found")
                self._json({})
            case _:
                raise NotFound("Not found")

    def _add_model(self, path: str) -> dict:
        added = own_models.add(Path(path))
        return {"added": added.id, "models": list_models()}

    def _upload(self, name: str, use, keep: bool = True, limit: float = float("inf")) -> dict:
        """Receive a file and hand it to ``use``. Browsers do not reveal its path, so a copy is needed."""
        remaining = int(self.headers["Content-Length"])
        if remaining > limit:
            self.close_connection = True
            raise ValueError("this file is too large")
        name = Path(name.replace("\\", "/")).name.lstrip(".") or "video"
        folder = self.app.scratch / f"upload{next(self.app.ids)}"
        folder.mkdir()
        try:
            with (folder / name).open("wb") as out:
                while remaining and (chunk := self.rfile.read(min(remaining, 1 << 20))):
                    out.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                raise ValueError("the upload was interrupted")
            answer = use(str(folder / name))
        except BaseException:
            self.close_connection = bool(remaining)
            keep = False
            raise
        finally:
            if not keep:
                shutil.rmtree(folder, ignore_errors=True)
        return answer


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let two copies silently share one port.
    allow_reuse_address = sys.platform != "win32"


def make_server(port: int) -> Server:
    handler = type("BoundHandler", (Handler,), {"app": App()})
    for candidate in [*range(port, port + 20), 0] if port else [0]:
        try:
            return Server(("127.0.0.1", candidate), handler)
        except OSError:
            continue
    raise RuntimeError("No free network port")


def serve(port: int = 7860, open_browser: bool = True) -> int:
    try:
        ffmpeg.tool("ffmpeg"), ffmpeg.tool("ffprobe")
    except ffmpeg.FFmpegError as e:
        print(e, file=sys.stderr)
        return 1
    server = make_server(port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Upres {__version__} is running at {url}")
    print(f"Processing on: {engine.available_devices()[0]['name']}")
    if engine.device_problem():
        print(f"Warning: {engine.device_problem()}")
    print("Keep this window open while you work. Press Ctrl+C to quit.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nClosing")
    finally:
        server.RequestHandlerClass.app.close()
        server.server_close()
    return 0
