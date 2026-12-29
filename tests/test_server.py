import dataclasses
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from upres import server
from upres.pipeline import Settings


@pytest.fixture
def call():
    instance = server.make_server(0)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{instance.server_address[1]}"

    def request(path, body=None, raw=None, headers=None):
        headers = {"X-Upres": "1", **(headers or {})}
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data, headers), timeout=60) as r:
                content, status, kind = r.read(), r.status, r.headers["Content-Type"]
        except urllib.error.HTTPError as e:
            content, status, kind = e.read(), e.code, e.headers["Content-Type"]
        return status, json.loads(content) if kind == "application/json" else content

    request.app = instance.RequestHandlerClass.app
    yield request
    instance.RequestHandlerClass.app.close()
    instance.shutdown()
    instance.server_close()


@pytest.fixture
def clip(make):
    return make("ui.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p")


SETTINGS = {"size": "2x", "codec": "h264", "hardware": False}


def wait(check, seconds=40):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if result := check():
            return result
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_other_websites_are_refused(call, clip):
    assert call("/api/state", headers={"Host": "evil.example"})[0] == 403
    assert call("/api/open", {"path": clip}, headers={"X-Upres": ""})[0] == 403
    assert call("/api/state")[0] == 200


def test_static_files_cannot_escape(call):
    assert call("/static/app.js")[0] == 200
    for path in ("/static/..%2fserver.py", "/static/../server.py", "/static/%2e%2e/server.py"):
        assert call(path)[0] == 404


def test_browse(call, clip):
    status, data = call("/api/browse?path=" + str(Path(clip).parent))
    assert status == 200 and "ui.mp4" in [f["name"] for f in data["files"]]
    assert call("/api/browse?path=/does/not/exist")[0] == 404


def test_frame_and_clip_preview(call, clip):
    media = call("/api/open", {"path": clip})[1]
    assert call(f"/api/still?id={media['id']}&t=1")[1][:2] == b"\xff\xd8"
    for seconds, names in ((0, ["before", "after"]), (1, ["clip"])):
        first = call("/api/preview", {"id": media["id"], "settings": SETTINGS, "time": 1, "seconds": seconds})[1]
        done = wait(lambda: (p := call("/api/preview/" + first["id"])[1])["state"] != "running" and p)
        assert (done["state"], done["files"], done["width"]) == ("done", names, 640)
        assert all(call(f"/api/preview/{first['id']}/{n}")[0] == 200 for n in names)


def test_queue_runs_jobs_in_order_without_overwriting(call, clip, tmp_path):
    media = call("/api/open", {"path": clip})[1]
    for _ in range(2):
        assert call("/api/jobs", {"id": media["id"], "settings": SETTINGS, "folder": str(tmp_path)})[0] == 200
    jobs = wait(lambda: (j := call("/api/jobs")[1]) and all(x["state"] == "done" for x in j) and j)
    assert [j["name"] for j in jobs] == ["ui_2x.mp4", "ui_2x_2.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ui_2x.mp4", "ui_2x_2.mp4"]


def test_watching_an_export(call, clip, tmp_path):
    id_ = call("/api/open", {"path": clip})[1]["id"]
    job = call("/api/jobs", {"id": id_, "settings": {**SETTINGS, "start": 0.4}, "folder": str(tmp_path)})[1]
    assert job["path"] == str(Path(clip).resolve())
    live = call.app.jobs[job["id"]].live
    number, times = 0, []
    while True:
        about, body = live.get(number, 200)
        if not body:
            break
        assert about["X-Number"] > number
        number = about["X-Number"]
        times.append(about["X-Time"])
        before, after = (cv2.imdecode(np.frombuffer(b, np.uint8), 1) for b in (body[:about["X-Split"]], body[about["X-Split"]:]))
        assert before.shape == after.shape == (112, 200, 3) and (about["X-Width"], about["X-Height"]) == (640, 360)
        assert np.abs(before.astype(int) - after).mean() < 6     # the same moment, not a neighbouring one
    assert about == {"X-Over": 1} and number == 40
    assert times == sorted(times) and times[0] >= 0.4 and times[-1] == pytest.approx(1.96)
    # The last picture can still be asked for in full size, until another export starts.
    status, body = call(f"/api/jobs/{job['id']}/live?after=0&width=9999")
    assert status == 200 and cv2.imdecode(np.frombuffer(body[body.index(b"\xff\xd9\xff\xd8") + 2:], np.uint8), 1).shape == (360, 640, 3)
    other = call("/api/jobs", {"id": id_, "settings": SETTINGS, "folder": str(tmp_path)})[1]
    wait(lambda: call.app.jobs[other["id"]].state == "done")
    assert call(f"/api/jobs/{job['id']}/live?after=0&width=100") == (200, b"")
    assert call("/api/jobs/j99/live?after=0&width=100")[0] == 404


def test_cancel_and_failure(call, clip, tmp_path):
    media = call("/api/open", {"path": clip})[1]
    blocked = tmp_path / "file"
    blocked.write_text("")
    call("/api/jobs", {"id": media["id"], "settings": SETTINGS, "folder": str(blocked / "x")})
    failed = wait(lambda: (j := call("/api/jobs")[1][0])["state"] == "failed" and j)
    assert failed["error"]
    job = call("/api/jobs", {"id": media["id"], "settings": SETTINGS, "folder": str(tmp_path)})[1]
    call(f"/api/jobs/{job['id']}/cancel", {})
    wait(lambda: call("/api/jobs")[1][1]["state"] == "cancelled")
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


def test_upload(call, clip):
    status, media = call("/api/upload?name=..%2F..%2Fmy%20clip.mp4", raw=Path(clip).read_bytes())
    assert status == 200 and media["name"] == "my clip.mp4"
    assert media["folder"].endswith("Upres")
    assert call("/api/upload?name=x.mp4", raw=b"junk")[0] == 400


def test_errors_are_readable(call):
    assert call("/api/open", {"path": "/nope.mp4"}) == (400, {"error": "File not found: /nope.mp4"})
    status, data = call("/api/preview", {"id": "m9", "settings": {}, "time": 0})
    assert status == 404 and "no longer open" in data["error"]


def test_listening_to_repaired_sound(call, clip, make):
    talkie = make("talk.mp4", "-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=3", "-f", "lavfi", "-i", "sine=300:d=3",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac")
    ask = lambda path: call("/api/preview", {  # noqa: E731
        "id": call("/api/open", {"path": path})[1]["id"], "settings": {**SETTINGS, "hiss": 0.5}, "time": 1,
        "seconds": 2, "sound": True})[1]["id"]
    done = lambda id_: wait(lambda: (s := call(f"/api/preview/{id_}")[1])["state"] != "running" and s)  # noqa: E731
    id_ = ask(talkie)
    assert done(id_)["files"] == ["before", "after"]
    assert call(f"/api/preview/{id_}/after")[1][:4] == b"fLaC"
    assert "no sound" in done(ask(clip))["error"]


def test_placing_the_corners_of_a_screen(call, clip):
    id_ = call("/api/open", {"path": clip})[1]["id"]
    ask = lambda **k: call("/api/screen", {"id": id_, "time": 0, **k})  # noqa: E731
    corners = "0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9,0.5"
    status, data = ask(corners=corners, shape="16:9")
    assert status == 200 and data["found"] and abs(data["width"] / data["height"] - 16 / 9) < 0.05
    assert len(data["corners"].split(",")) == 9
    assert ask(corners="0,0,0,1,1,1,1,0")[0] == 400
    assert len(ask()[1]["corners"].split(",")) == 9        # always something to start dragging from


# --- pausing ---

SLOW = {**SETTINGS, "denoise": 0.5}


@pytest.fixture
def long_clip(make):
    return make("long.mp4", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=8", "-c:v", "libx264", "-pix_fmt", "yuv420p")


def jobs(call):
    return call("/api/jobs")[1]


def started(call, number=0, frames=20):
    return wait(lambda: (j := jobs(call)[number])["state"] == "running" and j["done"] >= frames and j)


def test_pause_and_resume(call, long_clip, clip, tmp_path):
    for path in (long_clip, clip):
        id_ = call("/api/open", {"path": path})[1]["id"]
        call("/api/jobs", {"id": id_, "settings": SLOW, "folder": str(tmp_path)})
    started(call)
    assert call("/api/jobs/pause", {})[0] == 200
    first, second = wait(lambda: (j := jobs(call))[0]["state"] == "waiting" and j)
    assert first["paused"] and second["paused"] and first["message"] == "Paused" and 20 <= first["done"] < 200
    time.sleep(0.5)
    assert [j["state"] for j in jobs(call)] == ["waiting", "waiting"]   # the next one does not take its place
    from upres import engine
    assert not engine._cache
    call("/api/jobs/resume", {})
    assert started(call, frames=0)["done"] in (0, *range(first["done"], 401))
    assert wait(lambda: all(j["state"] == "done" for j in jobs(call)))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["long_2x.mp4", "ui_2x.mp4"]


def test_exports_come_back_after_a_restart(long_clip, tmp_path):
    def program():
        instance = server.App()
        instance.view = lambda: [j.view() for j in instance.jobs.values()]
        return instance

    first = program()
    media = first.open(long_clip)["id"]
    from upres.pipeline import Settings
    first.add_job(media, Settings.parse(SLOW), str(tmp_path))
    first.add_job(media, Settings.parse({**SLOW, "size": "1x"}), str(tmp_path))
    wait(lambda: first.view()[0]["done"] >= 20)
    second = program()                 # another copy leaves them alone
    assert not second.jobs
    first.add_job(second.open(long_clip)["id"] and media, Settings.parse({**SLOW, "size": "4x"}), str(tmp_path))
    second.close()
    first.close(wait=20)
    first._claim.close()               # as when the program ends
    assert not list(tmp_path.glob("*.mp4"))

    again = program()
    assert again.paused and [j["name"] for j in again.view()] == ["long_2x.mp4", "long_clean.mp4", "long_4x.mp4"]
    done = again.view()[0]["done"]
    assert done >= 20 and again.view()[0]["total"] == 200
    time.sleep(0.3)
    assert {j["state"] for j in again.view()} == {"waiting"}
    again.cancel(again.jobs[list(again.jobs)[2]])
    again.resume()
    wait(lambda: [j["state"] for j in again.view()] == ["done", "done", "cancelled"], 90)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["long_2x.mp4", "long_clean.mp4"]
    again.close()
    again._claim.close()
    last = program()
    assert not last.jobs and not last.paused
    last.close()


def test_cancelling_what_is_paused_deletes_it(call, long_clip, clip, tmp_path):
    id_ = call("/api/open", {"path": long_clip})[1]["id"]
    job = call("/api/jobs", {"id": id_, "settings": SLOW, "folder": str(tmp_path)})[1]
    started(call)
    call("/api/jobs/pause", {})
    wait(lambda: jobs(call)[0]["state"] == "waiting")
    assert list(tmp_path.iterdir())
    call(f"/api/jobs/{job['id']}/cancel", {})
    assert jobs(call)[0]["state"] == "cancelled" and not list(tmp_path.iterdir())
    # Nothing is left to resume, so new exports start right away.
    id_ = call("/api/open", {"path": clip})[1]["id"]
    call("/api/jobs", {"id": id_, "settings": SETTINGS, "folder": str(tmp_path)})
    wait(lambda: jobs(call)[1]["state"] == "done")


def test_cancelling_while_it_pauses(call, long_clip, tmp_path):
    id_ = call("/api/open", {"path": long_clip})[1]["id"]
    job = call("/api/jobs", {"id": id_, "settings": SLOW, "folder": str(tmp_path)})[1]
    started(call)
    call("/api/jobs/pause", {})
    call(f"/api/jobs/{job['id']}/cancel", {})
    wait(lambda: jobs(call)[0]["state"] == "cancelled")
    assert not list(tmp_path.iterdir())


def test_a_failed_export_carries_on(call, long_clip, tmp_path, monkeypatch):
    from upres import ffmpeg
    write, count = ffmpeg.Encoder.write, [0]

    def full(self, frame):
        count[0] += 1
        if count[0] == 60:
            raise ffmpeg.FFmpegError("The disk is full")
        write(self, frame)

    monkeypatch.setattr(ffmpeg.Encoder, "write", full)
    monkeypatch.setattr(server.pipeline, "PIECE_SECONDS", 0.2)
    id_ = call("/api/open", {"path": long_clip})[1]["id"]
    job = call("/api/jobs", {"id": id_, "settings": SETTINGS, "folder": str(tmp_path)})[1]
    failed = wait(lambda: (j := jobs(call)[0])["state"] == "failed" and j)
    assert "disk is full" in failed["error"]
    call("/api/jobs/clear", {"finished": True})
    assert len(jobs(call)) == 1        # what it has done is not thrown away by tidying up
    call(f"/api/jobs/{job['id']}/retry", {})
    wait(lambda: jobs(call)[0]["state"] == "done")
    assert count[0] < 60 + 200
    assert [p.name for p in tmp_path.iterdir()] == ["long_2x.mp4"]


def test_a_damaged_list_of_exports_is_ignored(tmp_path, monkeypatch):
    from upres import components
    monkeypatch.setenv("UPRES_HOME", str(tmp_path))
    for text in ("{", "3", '[{"path": 1}, 4, {"path": "a", "settings": {"odd": 1}, "target": "b", "find_screen": false, "suggest": false, "error": ""}]'):
        (components.data_dir() / "queue.json").write_text(text)
        app = server.App()
        assert not app.jobs
        app.close()
        app._claim.close()


def test_editing(call, make, tmp_path):
    """Scenes, black bars, cropping and joining, as the window asks for them."""
    clip = make("edit.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=1", "-f", "lavfi", "-i", "smptebars=s=320x180:r=25:d=1", "-filter_complex",
                "[0][1]concat=n=2,pad=320:240:0:30", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p")
    media = call("/api/open", {"path": clip})[1]
    preview = call("/api/scenes", {"id": media["id"]})[1]
    done = wait(lambda: (v := call(f"/api/preview/{preview['id']}")[1])["state"] == "done" and v)
    assert done["found"] == [1.0]
    crop = call("/api/bars", {"id": media["id"]})[1]["crop"]
    assert crop.startswith("0.00000,0.1")
    still = cv2.imdecode(np.frombuffer(call(f"/api/still?id={media['id']}&t=0&turn=90&crop=0,0,1,0.5")[1], np.uint8), 1)
    assert still.shape == (160, 240, 3)
    chosen = SETTINGS | {"model": "none", "size": "1x"}
    parts = json.dumps([[0, 0.4, {}], [1, 1.4, {"brightness": 0.3}]])
    call("/api/jobs", {"id": media["id"], "settings": chosen | {"parts": parts, "crop": crop}, "folder": str(tmp_path)})
    call("/api/jobs/batch", {"paths": [clip, clip], "settings": chosen, "folder": str(tmp_path), "join": True,
                             "edits": {clip: {"end": 0.4, "crop": crop, "codec": "av1"}}})
    jobs = wait(lambda: (j := call("/api/jobs")[1]) and all(x["state"] in ("done", "failed") for x in j) and j)
    assert [j["state"] for j in jobs] == ["done", "done"], jobs
    assert [Path(j["target"]).name for j in jobs] == ["edit_clean.mp4", "edit_joined_clean.mp4"] and jobs[1]["joined"] == 1
    from upres import ffmpeg
    for job in jobs:
        info = ffmpeg.probe(job["target"])
        assert info.codec == "h264" and info.height < 184 and abs(info.duration - 0.8) < 0.01
    assert call("/api/jobs", {"id": media["id"], "settings": chosen | {"parts": "[]"}, "folder": str(tmp_path)})[0] == 400


def test_joined_exports_come_back_after_a_restart(long_clip, clip, tmp_path):
    app = server.App()
    app.pause()
    app.add_batch([str(long_clip), str(clip)], SETTINGS | {"model": "none", "size": "1x"}, str(tmp_path), {}, False, False, {clip: {"turn": 90}}, True)
    app.close(wait=5)
    app._claim.close()
    again = server.App()
    job = next(iter(again.jobs.values()))
    assert [(path, s.turn) for path, s in job.more] == [(clip, 90)] and again.paused
    again.close(wait=5)


def test_preview_in_hdr(call, clip):
    media = call("/api/open", {"path": clip})[1]
    settings = SETTINGS | {"model": "none", "size": "1x", "codec": "h265", "hdr": "600"}

    def preview(seconds, **changes):
        asked = call("/api/preview", {"id": media["id"], "settings": settings | changes, "time": 0.5, "seconds": seconds, "hdr": "av1"})[1]
        done = wait(lambda: (v := call(f"/api/preview/{asked['id']}")[1])["state"] != "running" and v)
        assert done["state"] == "done", done
        return {name: call(f"/api/preview/{asked['id']}/{name}")[1] for name in done["files"]}

    pictures = preview(0)
    for name, brightest in (("before", 203), ("after", 600)):
        content = pictures[name]
        assert content[:4] == b"\x89PNG" and content[33 + 4:33 + 12] == b"cICP" + bytes([9, 16, 0, 1])
        picture = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
        from upres import hdr
        assert picture.dtype == np.uint16 and abs(picture.max() / 65535 - hdr.pq(brightest)) < 0.02
    films = preview(0.2)
    assert set(films) == {"clip"} and b"ftyp" in films["clip"][:12] and b"av01" in films["clip"]
    assert set(preview(0, hdr="off")) == {"before", "after"} and b"cICP" not in preview(0, hdr="off")["after"][:60]


def test_updates_need_the_windows_program(call, tmp_path):
    state = call("/api/update")[1]
    assert not state["possible"] and state["found"] is None
    (tmp_path / "Upres-Setup-9.exe").write_bytes(b"no")
    status, answer = call("/api/update/use", {"path": str(tmp_path / "Upres-Setup-9.exe")})
    assert status == 400 and "not an installer" in answer["error"]
    assert call("/api/update/install", {})[0] == 400 and call("/api/update/nonsense", {})[0] == 404


def test_every_setting_has_one_control():
    page = (Path(server.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    controls = re.findall(r'<(?:input|select)[^>]*\sname="(\w+)"', page) + re.findall(r'data-slider="(\w+)"', page)
    elsewhere = {"corners", "start", "end", "device", "tile", "turn", "crop", "parts", "sound"}   # set on the picture, the timeline or by the program
    assert len(controls) == len(set(controls)) and set(controls) == {f.name for f in dataclasses.fields(Settings)} - elsewhere
    ids = re.findall(r'\sid="([\w-]+)"', page)
    assert len(ids) == len(set(ids))
    used = set(re.findall(r'\$\("([\w-]+)"\)', (Path(server.__file__).parent / "static" / "app.js").read_text(encoding="utf-8")))
    assert used <= set(ids)
