"""Exercise app startup and safe project hand-offs using disposable profiles."""

import sqlite3
from copy import deepcopy

import pytest
from PySide6.QtWidgets import QInputDialog

from virtlab.access import Preferences
from virtlab.desktop import load_preferences, startup_project
from virtlab.desktop.prefs_defaults import defaults
from virtlab.desktop.window import Workbench
from virtlab.project import Project


def test_startup_isolated_example_and_non_project_collision(tmp_path):
    config = {**defaults(), "project_dir": str(tmp_path)}
    obstacle = tmp_path / "桌面抓放"
    obstacle.mkdir()
    (obstacle / "note").write_text("keep")
    source = Project.create(tmp_path / "bundle")
    rid = source.record("debug", {}, {}, [{"time": 0}], {})
    source.put("example", {"debug": rid})
    project = startup_project(None, config, sample=source.root)
    assert project.root == tmp_path / "桌面抓放 (2)"
    assert list(obstacle.iterdir()) == [obstacle / "note"]
    project.put("name", "edited")
    assert source.name == "桌面抓放"
    assert startup_project(None, config).name == "edited"
    assert startup_project(project.db, config).name == "edited"
    config.update(startup="new", simulation={"frequency": 25})
    first = startup_project(None, config)
    assert first.state(1)["simulation"]["frequency"] == 25
    assert not first.runs()
    assert startup_project(None, config).root.name == "Project_002"
    config.update(startup="recent", last_project=str(first.root))
    assert startup_project(None, config).root == first.root


def test_invalid_tutorial_never_leaves_a_partial_project(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "project.virtlab").write_text("broken")
    with pytest.raises(sqlite3.DatabaseError):
        startup_project(None, {**defaults(), "project_dir": str(tmp_path)}, sample=source)
    assert list(tmp_path.iterdir()) == [source]


def test_preferences_and_simulation_validation(tmp_path):
    prefs = Preferences(tmp_path / "cfg")
    prefs.save({"lang": "en", "shortcuts": {"focus": "B"}, "speed": 4})
    config = load_preferences(prefs)
    assert config["lang"] == "en" and config["shortcuts"]["agent"] == "Ctrl+J"
    assert config["shortcuts"]["focus"] == "B"
    for patch in ({"accent": "x"}, {"speed": 0}, {"shortcuts": []}, {"simulation": {"timestep": 0}}):
        prefs.save(patch)
        with pytest.raises(ValueError):
            load_preferences(prefs)
    with pytest.raises(ValueError):
        Project.create(tmp_path / "bad", simulation={"gravity": "heavy"})
    assert not (tmp_path / "bad").exists()


def test_project_switch_preserves_defaults_and_active_recording(qtbot, tmp_path, monkeypatch):
    prefs = Preferences(tmp_path / "cfg")
    p = Project.create(tmp_path / "initial")
    w = Workbench(p, {"confirm_exit": False, "project_dir": str(tmp_path)}, prefs)
    qtbot.addWidget(w)
    w.show()
    change = deepcopy(w.prefs)
    change["simulation"]["frequency"] = 25
    change["speed"] = 0.25
    w.apply(change)
    assert p.state()["simulation"]["frequency"] == 25 and "0.25×" in w.speed_button.text()
    w.set_project(Project.create(tmp_path / "other"))
    assert w.prefs["simulation"]["frequency"] == 50
    w.toggle_theme()
    assert load_preferences(prefs)["simulation"]["frequency"] == 25
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("My bench", True))
    w.new_project()
    assert w.project.root.name == "My bench"
    assert w.project.state(1)["simulation"]["frequency"] == 25
    broken = Project.create(tmp_path / "broken")
    with broken.connect() as db:
        db.execute("update revisions set digest='invalid'")
    previous, page = w.project, w.page
    with pytest.raises(ValueError, match="checksum"):
        w.set_project(broken)
    assert w.project is previous and w.page is page
    w.project.edit({"cube": {"color": "#F78720"}})
    w.start_record()
    w.step()
    w.undo()
    w.set_project(p)
    w.new_project()
    w.open_project()
    w.unpack()
    assert w.recording and w.project is previous and previous.state()["revision"] == 2
    w.stop_record()
    assert len(previous.run(w.ui["demo"])["frames"]) == 2
    w.close()
