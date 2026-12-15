import csv
import json

import pytest
from PySide6.QtWidgets import QApplication

from virtlab.access import Access, Preferences
from virtlab.desktop.experiments import export_comparison
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.runs import _stand_result, record_robot


@pytest.mark.integration
def test_standalone_robots_share_replay_and_comparison(qtbot, tmp_path, monkeypatch):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "lab")
    ids = []
    access = Access(project)
    for key in ("go2", "go2_menagerie"):
        robot = access.robot(builtin(key), save=True)
        assert robot["verified"]
        rid = record_robot(project)
        ids.append(rid)
        run = project.run(rid)
        assert run["result"]["success"] and run["result"]["reason"] == "standing"
        assert run["result"]["support"] == ["FL", "FR", "RL", "RR"]
        run["frames"][-2]["feet"] = ["FL", "RR"]
        assert not _stand_result(run["frames"])["success"]
        assert project.run(rid)["result"]["success"]
    access.robot(builtin("panda"), save=True)
    arm = record_robot(project, seconds=0.5)
    project.put("layout", {"mode": "debug", "debug": arm, "debug_time": 0.2})
    w = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    qtbot.wait(100)
    assert w.other_robot and w.world.model.nq == len(w.frame["qpos"])
    assert not w.page.center.error and not w.picture(arm, 0.1).isNull()
    w.switch("experiments")
    page = w.page
    assert arm in page.rows and len(page.chart.series[0][2]) == 26
    page.select(ids[0], side=0)
    page.select(ids[1], side=1)
    w.seek(2.75)
    qtbot.wait(175)
    for pane in page.panes:
        assert not pane.error and not pane.image.isNull()
        assert pane.frame["height"] > 0.26
    assert "机身高度" in page.chart.title
    assert page.cells[1][1].text() == page.cells[1][2].text() == "成功"
    assert page.cells[2][1].text() == "—"
    notices = []
    monkeypatch.setattr(w, "message", notices.append)
    page.new_branch()
    assert "回放" in notices[0]
    csvfile = tmp_path / "robot.csv"
    export_comparison(csvfile, page.original, page.branch)
    with csvfile.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 402 and data[0]["collision"] == ""
    report = tmp_path / "robot.json"
    export_comparison(report, page.original, page.branch)
    rows = json.loads(report.read_bytes())["runs"]
    assert rows[0]["model_sha256"] != rows[1]["model_sha256"]
    assert all(row["protocol"] is None and row["task"] == "go2-stand-v1" for row in rows)
    w.close()


def test_project_root_selection_survives_language_and_theme_changes(tmp_path, qtbot):
    title = "精细调试工作台 " + "对照实验" * 16 + " run 02"
    project = Project.create(tmp_path / "lab", name=title)
    Access(project).robot(builtin("go2"), save=True)
    w = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.switch("scene")
    w.select("project")
    w.language()
    w.toggle_theme()
    assert w.selection == "project" and w.page.inspector.key == "project"
    assert w.project_label.toolTip() == w.project_label.accessibleName() == title
    assert w.project_label.text() != title and w.project_label.text().endswith("02")
    w.close()
