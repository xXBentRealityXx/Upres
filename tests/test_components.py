"""What the installed Windows program downloads on its first start, and its link to Upres.exe."""

import hashlib
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from upres import components, desktop


def archive(**files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name.replace("__", "/"), content)
    return data.getvalue()


class Site:
    """A download server that can cut connections."""

    def __init__(self):
        self.files, self.requests, self.cuts = {}, [], 0
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                data = site.files[self.path]
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                site.requests.append((self.path, start))
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                body = data[start:]
                if site.cuts:
                    site.cuts -= 1
                    body = body[:len(body) // 2]
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def add(self, name, data, **extra):
        self.files["/" + name] = data
        return {"url": f"http://127.0.0.1:{self.server.server_address[1]}/{name}", "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), **extra}


@pytest.fixture
def site(monkeypatch, tmp_path):
    site = Site()
    monkeypatch.setenv("UPRES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(components, "MANIFEST", tmp_path / "components.json")
    monkeypatch.setattr(components, "runtime", lambda *_: "directml")
    monkeypatch.setattr(components.time, "sleep", lambda _: None)
    monkeypatch.setattr(components.sys, "path", [])
    site.write = lambda **parts: components.MANIFEST.write_text(json.dumps(parts))
    site.write(directml=[site.add("a.whl", archive(ort__code="x = 1")), site.add("b.whl", archive(nvidia__cuda__bin__c="dll"))],
               ffmpeg=[site.add("f.zip", archive(build__bin__ffmpeg="exe", build__doc__big="text"), only=["build/bin/ffmpeg"])])
    yield site
    site.server.shutdown()


def test_first_start_downloads_and_later_ones_do_not(site):
    seen = []
    components.install(lambda *a: seen.append(a))
    total = sum(map(len, site.files.values()))
    assert ("Downloading", total, total) in seen and seen[-1][0] == "Installing"
    components.activate()
    folder = Path(components.sys.path[0])
    assert (folder / "ort/code").read_text() == "x = 1"
    assert (folder / "nvidia/cuda/bin/c").exists()
    assert Path(components.program("ffmpeg")).read_text() == "exe"
    assert not list((folder.parent / components._folder("ffmpeg").name).glob("**/big"))
    assert sorted(p.name for p in folder.parent.iterdir()) == sorted([folder.name, components._folder("ffmpeg").name])
    count = len(site.requests)
    components.install()
    assert len(site.requests) == count


def test_interrupted_download_continues(site):
    site.cuts = 2
    components.install()
    assert [start for path, start in site.requests if path == "/a.whl"][1] > 0
    assert components._folder("directml").is_dir()


def test_giving_up_keeps_what_arrived(site):
    site.cuts = 0
    good, site.files["/b.whl"] = site.files["/b.whl"], b""
    with pytest.raises(RuntimeError, match="damaged"):
        components.install()
    assert not components._folder("directml").exists()
    site.files["/b.whl"] = good
    components.install()
    assert components._folder("directml").is_dir()


def test_no_connection_is_explained(site):
    site.server.shutdown()
    site.server.server_close()
    with pytest.raises(RuntimeError, match="internet connection"):
        components.install()


def test_update_replaces_only_what_changed(site):
    components.install()
    old, ffmpeg = components._folder("directml"), components._folder("ffmpeg")
    parts = json.loads(components.MANIFEST.read_text())
    site.write(directml=[site.add("new.whl", archive(ort="2"))], ffmpeg=parts["ffmpeg"])
    site.requests.clear()
    components.install()
    assert site.requests == [("/new.whl", 0)]
    assert not old.exists() and components._folder("directml").is_dir() and ffmpeg.is_dir()


def test_nothing_happens_outside_the_installed_program(monkeypatch, tmp_path):
    monkeypatch.setattr(components, "MANIFEST", tmp_path / "missing.json")
    components.install()
    components.activate()
    assert components.program("ffmpeg") is None


class Pipe:
    """A one-way text stream between two threads."""

    def __init__(self):
        self.lines, self.ready, self.closed = [], threading.Condition(), False

    def write(self, text):
        with self.ready:
            self.lines += text.splitlines(keepends=True)
            self.ready.notify()

    def flush(self):
        pass

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()

    def readline(self):
        with self.ready:
            assert self.ready.wait_for(lambda: self.lines or self.closed, 30)
            return self.lines.pop(0) if self.lines else ""


def test_link_to_the_window(monkeypatch):
    servers, problems = [], ["No room left"]

    def install(progress):
        progress("Downloading", 1, 10)
        if problems:
            raise RuntimeError(problems.pop())

    monkeypatch.setattr(components, "install", install)
    from upres import server
    make = server.make_server
    monkeypatch.setattr(server, "make_server", lambda port: servers.append(make(0)) or servers[0])
    to, back = Pipe(), Pipe()
    thread = threading.Thread(target=desktop.main, args=(to, back))
    thread.start()
    kind, state = back.readline().split(" ", 1)
    assert kind == "page" and json.loads(state) == {"action": "Downloading", "done": 1, "total": 10}
    assert json.loads(back.readline().split(" ", 1)[1]) == {"error": "No room left"}
    to.write("retry\n")
    while (line := back.readline()).startswith("page"):
        pass
    assert re.fullmatch(r"url http://127\.0\.0\.1:\d+/\n", line)
    servers[0].RequestHandlerClass.app.show(Path("/videos/Ünï film.mp4"))
    assert back.readline().startswith("show ")
    to.close()
    thread.join(20)
    assert not thread.is_alive() and not servers[0].RequestHandlerClass.app.scratch.exists()


def test_nvidia_cards_also_get_tensorrt(site, monkeypatch):
    monkeypatch.setattr(components, "runtime", lambda *_: "cuda")
    old = {"cuda": [site.add("a.whl", archive(ort__code="x = 1"))], "ffmpeg": [site.add("f.zip", archive(ffmpeg="exe"))]}
    site.write(**old, tensorrt=[])
    components.install()
    site.requests.clear()
    site.write(**old, tensorrt=[site.add("t.whl", archive(plugin__code="y = 1"))])
    components.install()
    assert [path for path, _ in site.requests] == ["/t.whl"]     # an update does not fetch the large part again
    components.activate()
    assert [Path(p).name.split("-")[0] for p in components.sys.path] == ["tensorrt", "cuda"]
