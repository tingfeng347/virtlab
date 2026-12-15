import pytest

from virtlab.access import Access, Preferences
from virtlab.project import Project
from virtlab.robots import builtin


def test_format_and_dependency_checks_precede_reads(tmp_path):
    project = Project.create(tmp_path / "p")
    access = Access(project)
    xml = project.root / "robot.xml"
    xml.write_text(
        '<robot name="test"><link name="base"><visual><geometry>'
        '<mesh filename="not-present.stl"/></geometry></visual></link></robot>'
    )
    access.grants["urdf"]["enabled"] = False
    for saving in (False, True):
        with pytest.raises(PermissionError, match="urdf"):
            access.robot(xml, save=saving)
    assert not (project.root / "assets").exists()
    assert project.state()["robot"] is None
    access.grants["mjcf"]["files"] = "none"
    with pytest.raises(PermissionError, match="mjcf"):
        access.session(builtin("go2"))


def test_external_scope_and_secret_preferences(tmp_path):
    project = Project.create(tmp_path / "p")
    access = Access(project)
    xml = tmp_path / "a" / "arm.xml"
    xml.parent.mkdir()
    xml.write_text('<mujoco><worldbody><geom type="box" size="1 1 1"/></worldbody></mujoco>')
    with pytest.raises(PermissionError):
        access.robot(xml)
    access.grants["mjcf"]["files"] = "selected"
    assert access.robot(xml)["visible"]
    with pytest.raises(PermissionError):
        access.require("mjcf", "files", tmp_path / "b" / "arm.xml", selected=xml)
    for op in ("process", "network"):
        with pytest.raises(PermissionError):
            access.require("mjcf", op)
    prefs = Preferences(tmp_path / "settings")
    prefs.save({"lang": "zh"})
    with pytest.raises(ValueError):
        prefs.save({"model": {"api_key": "must not persist"}})
    assert prefs.read() == {"lang": "zh"}


def test_bundled_models_use_resolved_root_only(tmp_path, monkeypatch):
    import virtlab

    project = Project.create(tmp_path / "project")
    access = Access(project)
    app = tmp_path / "Contents/Frameworks/virtlab"
    resources = tmp_path / "Contents/Resources/virtlab"
    app.mkdir(parents=True)
    (resources / "models").mkdir(parents=True)
    (app / "models").symlink_to(resources / "models", target_is_directory=True)
    monkeypatch.setattr(virtlab, "__file__", str(app / "__init__.py"))
    xml = resources / "models/robot.xml"
    xml.write_text('<mujoco><worldbody><geom type="box" size="1 1 1"/></worldbody></mujoco>')
    assert access.robot(app / "models/robot.xml")["visible"]
    with pytest.raises(PermissionError):
        access.require("mjcf", "files", resources / "desktop/file")
    access.grants["mjcf"]["files"] = "none"
    with pytest.raises(PermissionError):
        access.robot(xml)
