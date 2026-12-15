"""A project-scoped inspection uses the same live grants as a saved import."""

from pathlib import Path

import pytest

from virtlab.__main__ import execute, parser
from virtlab.access import Access, Preferences, default_grants
from virtlab.project import Project


def inspect(path, project=None):
    args = ["-p", str(project.root)] if project is not None else []
    return execute(parser().parse_args([*args, "inspect", str(path)]))


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return Project.create(tmp_path / "测试 项目")


def test_inspect_checks_grants_for_every_read_and_keeps_standalone_inspect(project, monkeypatch):
    folder = project.root.parent / "项目外 模型"
    folder.mkdir()
    model = folder / "robot.xml"
    model.write_text('<mujoco><include file="part.xml"/></mujoco>', encoding="utf-8")
    part = folder / "part.xml"
    part.write_text(
        '<mujocoinclude><worldbody><geom type="sphere" size=".1"/></worldbody></mujocoinclude>',
        encoding="utf-8",
    )
    before = project.state()
    grants = default_grants()
    prefs = Preferences()
    with pytest.raises(PermissionError, match="mjcf"):
        inspect(model, project)

    checked = set()
    require = Access.require

    def check(self, plugin, capability=None, path=None, **kwargs):
        checked.add((plugin, Path(path).name))
        return require(self, plugin, capability, path, **kwargs)

    monkeypatch.setattr(Access, "require", check)
    grants["mjcf"]["files"] = "selected"
    prefs.save({"plugins": grants})
    assert inspect(model, project)["visible"]
    assert checked == {("mjcf", "robot.xml"), ("mjcf", "part.xml")}
    grants["mjcf"]["files"] = "none"
    prefs.save({"plugins": grants})
    with pytest.raises(PermissionError, match="mjcf"):
        inspect(model, project)
    with pytest.raises(PermissionError, match="mjcf"):
        inspect("go2", project)
    assert inspect(model)["visible"]
    assert project.state() == before
    assert not (project.root / "assets").exists()


def test_inspect_checks_actual_format_before_loading_dependencies(project):
    model = project.root / "robot.xml"
    model.write_text(
        '<robot name="test"><link name="base"><visual><geometry>'
        '<mesh filename="not-present.stl"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    grants = default_grants()
    grants["urdf"]["enabled"] = False
    Preferences().save({"plugins": grants})
    with pytest.raises(PermissionError, match="urdf"):
        inspect(model, project)
