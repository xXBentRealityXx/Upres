"""Updating from a file or from GitHub, without the network."""

import hashlib
import io
import json
import time
import urllib.error
import zipfile

import pytest

from upres import components, updates
from upres.updates import UpdateError


def installer(version="99.1.0", product="Upres") -> bytes:
    words = lambda *w: b"".join(x.encode("utf-16le") + b"\0\0\0\0" for x in w)  # noqa: E731
    rest = bytes(3_000_000) + words("ProductName", product, "FileVersion", "1.1", "ProductVersion", version) + bytes(5000)
    return b"MZ" + bytes(1000) + b"\xef\xbe\xad\xdeNullsoftInst" + (1000).to_bytes(4, "little") + (len(rest) + 28).to_bytes(4, "little") + rest


def test_an_unfinished_download_is_refused(tmp_path):
    whole = installer()
    (tmp_path / "Upres-Setup-99.1.0.exe").write_bytes(whole[:-100])
    with pytest.raises(UpdateError, match="incomplete"):
        updates.prepare(tmp_path / "Upres-Setup-99.1.0.exe")
    (tmp_path / "Upres-Setup-99.1.0.exe").write_bytes(whole)
    assert updates.prepare(tmp_path / "Upres-Setup-99.1.0.exe")[1] == "99.1.0"


def zipped(content: bytes, name="Upres-Setup-99.1.0.exe") -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(name, content)
    return out.getvalue()


@pytest.fixture
def github(monkeypatch):
    """Answers in place of GitHub. ``pages`` maps addresses to their content."""
    pages, asked = {}, []

    def answer(request, timeout):
        asked.append(request)
        if request.full_url not in pages:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        return io.BytesIO(pages[request.full_url])

    def release(version="99.1.0", content=None, **changes):
        content = zipped(installer(version), f"Upres-Setup-{version}.exe") if content is None else content
        file = {"name": f"Upres-Setup-{version}.zip", "size": len(content), "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
                "browser_download_url": "https://github.com/some/upres/releases/download/v1/file.zip"} | changes
        pages["https://api.github.com/repos/some/upres/releases/latest"] = json.dumps({"body": "New things", "assets": [
            {"name": "source.zip"}, file]}).encode()
        pages[file["browser_download_url"]] = content

    monkeypatch.setattr(updates.urllib.request, "urlopen", answer)
    release.asked = asked
    return release


def wait(updater):
    until = time.monotonic() + 10
    while updater.state in ("checking", "downloading"):
        assert time.monotonic() < until
        time.sleep(0.01)
    return updater.view()


def test_takes_an_installer_or_a_zip_with_one(tmp_path):
    for name, content in (("Upres-Setup-99.1.0.exe", installer()), ("anything.zip", zipped(installer()))):
        (tmp_path / name).write_bytes(content)
        started = []
        updater = updates.Updater(started.append)
        assert updater.use(str(tmp_path / name)) == "99.1.0" and updater.view()["state"] == "ready"
        updater.start_install()
        assert started[0].read_bytes() == installer() and started[0].is_relative_to(components.data_dir())
        assert (tmp_path / name).exists()
    updates.clean()
    assert not started[0].exists()
    with pytest.raises(UpdateError, match="no longer there"):
        updater.start_install()


@pytest.mark.parametrize("name, content, why", [
    ("other.exe", installer(product="Other"), "not an installer"), ("text.exe", b"hello", "not an installer"), ("empty.exe", b"", "not an installer"),
    ("old.exe", installer("1.2.0"), "already have"), ("old.zip", zipped(installer("1.2.0")), "already have"),
    ("broken.zip", b"PK nonsense", "damaged"), ("videos.zip", zipped(installer(), "holiday.exe"), "no installer")])
def test_refuses_anything_else(tmp_path, name, content, why):
    (tmp_path / name).write_bytes(content)
    updater = updates.Updater(lambda _p: None)
    with pytest.raises(UpdateError, match=why):
        updater.use(str(tmp_path / name))
    with pytest.raises(UpdateError):
        updater.start_install()
    assert not list((components.data_dir() / "update").glob("*.exe"))


def test_finds_and_downloads_a_release(github):
    github()
    updates.use_repository("https://github.com/some/upres/releases")
    started = []
    updater = updates.Updater(started.append)
    updater.check()
    assert wait(updater)["found"]["version"] == "99.1.0" and updater.view()["found"]["notes"] == "New things"
    updater.download()
    view = wait(updater)
    assert view["state"] == "ready" and not view["error"]
    updater.start_install()
    assert started[0].read_bytes() == installer()
    # Nothing about the user goes out.
    assert all(r.get_header("User-agent") == "upres" and not r.data for r in github.asked)


def test_a_changed_download_is_thrown_away(github):
    updates.use_repository("some/upres")
    for changes, why in (({"digest": "sha256:" + "0" * 64}, "damaged"), ({"digest": None}, "no checksum"), ({"size": 1000}, "damaged"),
                         ({"browser_download_url": "http://elsewhere.example/file.zip"}, "no checksum")):
        github(**changes)
        updater = updates.Updater()
        updater.check()
        wait(updater)
        updater.download()
        view = wait(updater)
        assert why in view["error"] and view["state"] == "idle"
        assert not list((components.data_dir() / "update").glob("*"))


def test_nothing_newer(github):
    github("1.0.0")
    updates.use_repository("some/upres")
    updater = updates.Updater()
    updater.check()
    assert wait(updater)["found"] is None and updater.view()["checked"] and not updater.view()["error"]


def test_page_without_releases(github):
    updates.use_repository("nobody/nothing")
    updater = updates.Updater()
    updater.check()
    assert "No releases" in wait(updater)["error"]


def test_where_to_look():
    assert updates.repository() == updates.REPOSITORY
    for text in ("a-b/c.d", "github.com/a-b/c.d", "https://www.github.com/a-b/c.d/", "https://github.com/a-b/c.d.git", " a-b/c.d "):
        assert updates.use_repository(text) == "a-b/c.d" == updates.repository()
    for text in ("a", "../x", "a/b?c=d", "https://elsewhere.example/a/b", "a b/c"):
        with pytest.raises(UpdateError):
            updates.use_repository(text)
    assert updates.use_repository("") == ""
