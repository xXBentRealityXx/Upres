"""Several videos at once, saved settings, and comparing models."""

import shutil

import cv2
import numpy as np
import pytest

from test_server import SETTINGS, call, clip, wait  # noqa: F401  (fixtures)
from upres import batch, cli, ffmpeg, pipeline, presets, server


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    """Keep saved presets away from the real ones, but use the models that are there."""
    monkeypatch.setattr(presets, "_file", lambda: tmp_path / "presets.json")


def touch(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"x")


def test_folders_are_searched_in_a_natural_order(tmp_path):
    touch(tmp_path, "s1/ep 10.mkv", "s1/ep 2.mkv", "s1/ep 1.MKV", "s2/ep 1.mkv", "s1/cover.jpg", ".hidden/a.mp4", "s1/._ep 1.mkv")
    found, skipped = batch.find_videos([str(tmp_path)])
    assert [str(p.relative_to(tmp_path)) for p in found] == ["s1/ep 1.MKV", "s1/ep 2.mkv", "s1/ep 10.mkv", "s2/ep 1.mkv"] and skipped == 0


def test_results_of_earlier_exports_are_left_out(tmp_path):
    touch(tmp_path, "a.mp4", "a_2x.mp4", "a_2x_2.mp4", "a_1080p.mkv", "a_clean.mp4", "a_2x_slow4x.mp4", "lonely_2x.mp4", "a_b.mp4")
    found, skipped = batch.find_videos([str(tmp_path)])
    assert {p.name for p in found} == {"a.mp4", "lonely_2x.mp4", "a_b.mp4"} and skipped == 5
    assert [p.name for p in batch.find_videos([str(tmp_path / "a_2x.mp4")])[0]] == ["a_2x.mp4"]   # asked for by name


def test_every_name_that_upres_gives_is_recognized(tmp_path):
    touch(tmp_path, "film.mp4")
    for options in ({"size": "1x"}, {"size": "2x"}, {"size": "4x"}, {"size": "2160p"}, {"size": "1x", "slow": 4}, {"size": "1080p", "slow": 2}):
        name = pipeline.default_target(str(tmp_path / "film.mp4"), pipeline.Settings.parse(options)).name
        touch(tmp_path, name)
        assert batch.find_videos([str(tmp_path)])[1] >= 1, name
    assert [p.name for p in batch.find_videos([str(tmp_path)])[0]] == ["film.mp4"]


def test_a_whole_drive_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "LIMIT", 2)
    touch(tmp_path, "a.mp4", "b.mp4", "c.mp4")
    with pytest.raises(ValueError, match="more than 2"):
        batch.find_videos([str(tmp_path)])


def test_a_folder_is_exported_and_a_damaged_file_does_not_stop_it(call, clip, tmp_path):  # noqa: F811
    for name in ("one.mp4", "sub/two.mp4"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(clip, tmp_path / name)
    touch(tmp_path, "broken.mp4")
    found = call("/api/videos", {"paths": [str(tmp_path)]})[1]["videos"]
    assert [v["name"] for v in found] == ["broken.mp4", "one.mp4", "two.mp4"]
    settings = {**SETTINGS, "model": "none", "start": 1.0}
    jobs = call("/api/jobs/batch", {"paths": [v["path"] for v in found], "settings": settings, "folder": ""})[1]
    assert len(jobs) == 3
    done = wait(lambda: (j := call("/api/jobs")[1]) and all(x["state"] in ("done", "failed") for x in j) and j)
    assert [j["state"] for j in done] == ["failed", "done", "done"] and done[0]["error"]
    assert ffmpeg.probe(str(tmp_path / "sub/two_2x.mp4")).duration == pytest.approx(2, abs=0.1)   # not cut
    assert (tmp_path / "one_2x.mp4").exists()
    call("/api/jobs/clear", {"finished": True})
    assert call("/api/jobs")[1] == []


def test_cancel_all(call, clip, tmp_path):  # noqa: F811
    paths = []
    for n in range(4):
        paths.append(str(shutil.copy(clip, tmp_path / f"{n}.mp4")))
    call("/api/jobs/batch", {"paths": paths, "settings": SETTINGS, "folder": ""})
    call("/api/jobs/clear", {"finished": False})
    done = wait(lambda: (j := call("/api/jobs")[1]) and all(x["state"] not in ("waiting", "running") for x in j) and j)
    assert {j["state"] for j in done} <= {"cancelled"}
    assert sorted(p.name for p in tmp_path.glob("*.mp4")) == ["0.mp4", "1.mp4", "2.mp4", "3.mp4"]


def test_impossible_settings_are_refused_before_queueing(call, clip):  # noqa: F811
    assert call("/api/jobs/batch", {"paths": [clip], "settings": {"size": "huge"}, "folder": ""})[0] == 400
    assert call("/api/jobs")[1] == []


def job(path, tmp_path, settings, **options):
    out = server.Job("j1", path, pipeline.Settings.parse(settings), tmp_path / "out.mp4", **options)
    out.prepare()
    return out


def test_the_screen_is_looked_for_in_each_video(monkeypatch, clip, tmp_path):  # noqa: F811
    marks = "0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9,0.5"
    monkeypatch.setattr(server.screen, "find", lambda *_: marks)
    found = job(clip, tmp_path, {"stabilize": 0.5}, find_screen=True)
    assert found.settings.corners == marks and found.settings.stabilize == 0
    monkeypatch.setattr(server.screen, "find", lambda *_: None)
    with pytest.raises(pipeline.SettingsError, match="No screen"):
        job(clip, tmp_path, {}, find_screen=True)


def test_only_videos_without_corners_are_searched(call, clip, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(call.app, "wake", type("Quiet", (), {"__enter__": lambda s: s, "__exit__": lambda *_: None, "notify": lambda s: None})())
    marks = "0.1,0.1,0.9,0.1,0.9,0.9,0.1,0.9,0.5"
    jobs = call.app.add_batch(["/a.mp4", "/b.mp4"], {}, str(tmp_path), {"/a.mp4": marks}, True, False)
    assert [(j.settings.corners, j.find_screen) for j in jobs] == [(marks, False), ("", True)]


def test_clean_up_can_be_chosen_for_each_video(clip, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server, "analyze", lambda *_: {"settings": {"denoise": 0.7, "size": "4x"}, "findings": []})
    chosen = job(clip, tmp_path, {"size": "2x", "sharpen": 0.2}, suggest=True).settings
    assert (chosen.denoise, chosen.size, chosen.sharpen) == (0.7, "2x", 0.2)


# --- presets ---


def test_ready_made_presets_are_possible_settings():
    for name, settings in presets.READY_MADE.items():
        pipeline.Settings.parse({k: v for k, v in settings.items() if k != "screen"})
        assert presets.find(name.upper())["name"] == name


def test_presets_are_saved_replaced_and_deleted(call):  # noqa: F811
    before = len(call("/api/state")[1]["presets"])
    settings = {"size": "4x", "denoise": 0.3, "start": 5, "corners": "", "device": "cpu"}
    call("/api/presets", {"name": "  Old   family DVDs ", "settings": settings, "screen": True})
    call("/api/presets", {"name": "old family dvds", "settings": {**settings, "denoise": 0.6}})
    listed = call("/api/state")[1]["presets"]
    assert len(listed) == before + 1
    assert listed[-1] == {"name": "old family dvds", "own": True, "screen": False, "settings": {"size": "4x", "denoise": 0.6}}
    assert len(call("/api/presets/delete", {"name": "old family dvds"})[1]) == before


@pytest.mark.parametrize("name, settings", [("", {}), ("x" * 61, {}), ("phone video", {}), ("Mine", {"size": "huge"})])
def test_presets_that_make_no_sense_are_refused(call, name, settings):  # noqa: F811
    assert call("/api/presets", {"name": name, "settings": settings})[0] == 400


def test_a_damaged_preset_file_is_ignored(tmp_path):
    (tmp_path / "presets.json").write_text("[1, 2")
    assert not any(p["own"] for p in presets.everything())


def test_command_line_uses_presets_and_folders(monkeypatch, clip, tmp_path, capsys):  # noqa: F811
    presets.save("Mine", {"size": "4x", "denoise": 0.6, "hum": True, "codec": "h264"})
    shutil.copy(clip, tmp_path / "a.mp4")
    shutil.copy(clip, tmp_path / "b.mp4")
    ran = []
    monkeypatch.setattr(pipeline, "process", lambda info, target, settings, **_: ran.append((target.name, settings)))
    assert cli.main(["run", str(tmp_path), "--preset", "mine", "--denoise", "0.2"]) == 0
    assert [name for name, _ in ran] == ["a_4x.mp4", "b_4x.mp4"]
    assert all((s.size, s.denoise, s.hum, s.codec) == ("4x", 0.2, True, "h264") for _, s in ran)
    assert cli.main(["run", clip, "--preset", "nothing"]) == 1
    assert "The presets are: DVD" in capsys.readouterr().err


# --- comparing ---


def test_models_are_compared_on_one_frame(call, clip, monkeypatch):  # noqa: F811
    real = pipeline.preview_frame

    def frame(info, position, settings, progress, timing):
        if settings.model == "video":
            raise RuntimeError("no room")
        return real(info, position, settings, progress, timing)

    monkeypatch.setattr(pipeline, "preview_frame", frame)
    media = call("/api/open", {"path": clip})[1]["id"]
    first = call("/api/compare", {"id": media, "settings": SETTINGS, "time": 1, "models": ["general", "video", "animation"]})[1]
    done = wait(lambda: (p := call("/api/preview/" + first["id"])[1])["state"] != "running" and p)
    assert done["state"] == "done" and done["files"] == ["before", "general", "animation"]
    assert done["models"][1]["error"] == "no room" and done["models"][0]["fps"] > 0 and done["models"][2]["fps"] > 0
    pictures = [cv2.imdecode(np.frombuffer(call(f"/api/preview/{first['id']}/{n}")[1], np.uint8), 1) for n in done["files"]]
    assert pictures[1].shape == pictures[2].shape == (done["height"], done["width"], 3) == (360, 640, 3)


@pytest.mark.parametrize("names", [["general"], ["general", "general"], ["general", "nothing"], ["general", "detail", "video", "animation", "detail2x"]])
def test_only_two_to_four_models_are_compared(call, clip, names):  # noqa: F811
    media = call("/api/open", {"path": clip})[1]["id"]
    assert call("/api/compare", {"id": media, "settings": SETTINGS, "time": 1, "models": names})[0] == 400
