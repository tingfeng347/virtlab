"""The same project engine serves human, CLI and Agent changes."""

from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
import pytest

from virtlab.project import Conflict, Project, validate


def test_rotated_overlap_matches_mujoco_axes():
    from virtlab.physics import default_scene

    scene = default_scene()
    cube = scene["cube"]
    cube.update(position=[0, 0, 0], rotation=[43, -18, 23], size=[0.3, 0.07, 0.13])
    spare = scene["spare"]
    q, matrix = np.empty(4), np.empty(9)
    mj.mju_euler2Quat(q, np.radians(cube["rotation"]), "xyz")
    mj.mju_quat2Mat(matrix, q)
    radius = abs(matrix.reshape(3, 3)) @ np.array(cube["size"]) * 0.5
    for axis in range(3):
        spare["position"] = [0.0, 0.0, 0.0]
        spare["position"][axis] = float(radius[axis] + 0.02)
        pair = {"cube": cube, "spare": spare}
        assert not validate(pair)
        spare["position"][axis] -= 0.001
        assert validate(pair)[0].startswith("cube ↔ spare · 包围盒相交 1.0 mm")


def test_concurrent_preview_and_conflict_results_are_isolated(tmp_path):
    project = Project.create(tmp_path / "document")
    project.edit({"bin": {"name": "保留人工修改"}})

    def run(i):
        change = {"bin": {"name": f"计划 {i}"}}
        if i % 2:
            with pytest.raises(Conflict, match="bin.name"):
                project.edit(change, actor="modeler")
        else:
            plan = project.preview(change, actor="modeler")
            assert plan["conflicts"] == ["bin.name"]
            assert plan["diff"] == [["bin.name", "保留人工修改", f"计划 {i}"]]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, range(64)))
    assert project.state()["revision"] == 2


def test_only_people_can_accept_overlapping_geometry(tmp_path):
    p = Project.create(tmp_path / "scene")
    change = {"bin": {"position": [0.39, 0, 0.05]}}
    with pytest.raises(ValueError, match="包围盒相交"):
        p.edit(change, allow_overlap=True, actor="modeler")
    with pytest.raises(ValueError):
        p.edit({"bin": {"size": [0.1, 0, 0.1]}}, allow_overlap=True)
    assert p.edit(change, allow_overlap=True) == 2
    with pytest.raises(Conflict):
        p.edit({"bin": {"name": "过时"}}, base=1)


def test_blank_names_follow_unicode_whitespace_rules(tmp_path):
    p = Project.create(tmp_path / "blank")
    for blank in [" \t", "\u3000", "\u00a0\u202f\u2009", "\x1c\u0085\u2028"]:
        assert p.preview({"cube": {"name": blank}})["errors"] == ["cube · name / kind"]
    assert not p.preview({"cube": {"name": "\u3000方块\u3000"}})["errors"]


def test_blank_segment_label_cannot_hide_an_incomplete_annotation(tmp_path):
    p = Project.create(tmp_path / "labels")
    rid = p.record("demo", p.state(), {"duration": 1.0}, [{"time": 0.0}], {}, labels={})
    with pytest.raises(ValueError, match="Invalid segment range"):
        p.annotate(rid, segments=[{"start": 0.2, "end": 0.4, "label": "\u3000"}])
    assert p.run(rid)["labels"] == {}


@pytest.mark.parametrize("bad", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_edits_have_field_diagnostics_and_never_commit(tmp_path, bad):
    p = Project.create(tmp_path / "numbers")
    scene = p.state()["scene"]
    scene["cube"]["position"][1] = bad
    scene["bin"]["friction"] = bad
    assert set(validate(scene)) == {"cube · position", "bin · mass / friction / roughness"}
    patch = {"cube": {"position": [0, bad, 0]}}
    assert p.preview(patch)["errors"] == ["cube · position"]
    with pytest.raises(ValueError, match="cube · position"):
        p.edit(patch, allow_overlap=True)
    with pytest.raises(ValueError, match="Invalid object patch"):
        p.edit({"cube": bad})
    assert p.state()["revision"] == 1
