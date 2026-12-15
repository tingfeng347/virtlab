import pytest

from virtlab.project import Conflict, Project, repair, validate


@pytest.fixture
def p(tmp_path):
    return Project.create(tmp_path / "桌面")


def test_overrides_and_validation(p):
    assert not validate(p.state()["scene"])
    plan = p.preview({"bin": {"size": [0.28, 0.18, 0.1]}}, actor="modeler")
    p.edit({"bin": {"position": [0.50, -0.18, 0.05]}})
    with pytest.raises(Conflict):
        p.edit({"bin": {"size": [0.28, 0.18, 0.1]}}, actor="modeler", base=plan["base"])
    p.edit({"bin": {"size": [0.28, 0.18, 0.1]}}, actor="modeler")
    with pytest.raises(Conflict):
        p.edit({"bin": {"position": [0.55, -0.22, 0.05]}}, actor="modeler")
    assert Project(p.root).state()["scene"]["bin"]["position"][0] == 0.50
    assert p.state(1)["scene"]["bin"]["size"][0] == 0.24
    with pytest.raises(ValueError, match="cube"):
        p.edit({"bin": {"position": [0.39, 0, 0.05]}})
    broken = p.state()["scene"]
    broken["cube"].update(mass=None, inertia=None)
    assert validate(broken)
    fixed, changes = repair(broken)
    assert changes["cube"]["mass"] > 0 and not validate(fixed)


def test_rights_and_separation(p):
    p.configure(reward={"lift": 3}, actor="researcher")
    p.propose_protocol({"timeout": 20})
    assert p.state()["protocol"]["version"] == 1
    with pytest.raises(PermissionError):
        p.configure(protocol={"timeout": 20}, actor="researcher")
    p.configure(protocol={"timeout": 20})
    assert p.state()["protocol"]["version"] == 2
    p.restore_scene(1)
    assert p.state()["protocol"]["timeout"] == 20
    with pytest.raises(ValueError):
        p.configure(protocol={"observations": ["cube"]})
    r = p.record("evaluation", p.state(), {"success": False}, [{"time": 0.3}], {})
    with pytest.raises(PermissionError):
        p.annotate(r, selected=True)
    assert p.run(r)["frames"][0]["time"] == 0.3
    d = p.record("demo", p.state(), {"duration": 1}, [{"time": 1}], {}, labels={})
    assert p.annotate(d, selected=True)["selected"]
    with pytest.raises(ValueError):
        p.annotate(d, segments=[{"label": "移动", "start": 0.65, "end": 1.1}])
