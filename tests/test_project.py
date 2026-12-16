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


@pytest.mark.parametrize("missing", [None, 0, 0.0])
def test_estimated_inertia_roundtrip_preserves_manual_override(p, missing):
    from virtlab.agent import Tools
    from virtlab.runs import make_world

    modeler = Tools(p, "modeler", writes=True)
    scene = modeler.call("scene", {})
    scene["cube"].update(mass=missing, inertia=missing, friction=None)
    proposal = modeler.call("repair", {"scene": scene})
    assert not proposal["errors"]
    estimates = proposal["estimates"]
    assert set(estimates["cube"]) == {"inertia", "mass", "friction"}
    plan = modeler.call("preview", {"changes": estimates})
    version = modeler.call("apply", {"changes": estimates, "base": plan["base"]})
    assert version == 2
    assert modeler.call("sources", {})["cube"]["inertia"] == "estimated"
    world = make_world(p, p.state())
    assert world.model.body("cube").inertia == pytest.approx(estimates["cube"]["inertia"])
    manual = [0.000020, 0.000021, 0.000022]
    p.edit({"cube": {"inertia": manual}})
    assert modeler.call("sources", {})["cube"]["inertia"] == "manual"
    with pytest.raises(Conflict):
        modeler.call("apply", {"changes": estimates, "base": 3})
    assert p.state()["scene"]["cube"]["inertia"] == manual


def test_repair_does_not_replace_an_invalid_inertia_vector(p):
    scene = p.state()["scene"]
    scene["cube"]["inertia"] = [0, 0, 0]
    fixed, changes = repair(scene)
    assert fixed == scene and not changes
    assert validate(fixed) == ["cube · inertia"]


@pytest.mark.parametrize(
    "change",
    [
        {"cube": {"position": [0.42, 0, 0.99]}},
        {"camera": {"position": [0.40, -0.12, 0.058]}},
        {"table": {"size": [0.00001, 0.5, 0.02]}},
        {"spare": {"inertia": [1, 1, 3]}},
        {"spare": {"mass": True}},
        {"bin": {"fixed": None}},
        {"spare": {"position": [True, 0.2, 0.3]}},
    ],
)
def test_unusable_geometry_does_not_become_a_durable_revision(p, change):
    assert p.preview(change)["errors"]
    with pytest.raises(ValueError):
        p.edit(change, allow_overlap=True)
    assert p.state()["revision"] == 1


@pytest.mark.parametrize("name", ["link0", "project", "floor", "arm", "gripper", "world", "bin_floor"])
def test_reserved_names_and_compiled_model_collisions(p, name):
    cube = p.state()["scene"]["cube"]
    change = {name: {**cube, "position": [0.2, 0.15, 0.02]}}
    assert p.preview(change)["errors"]
    with pytest.raises(ValueError):
        p.edit(change)
    assert name not in p.state()["scene"]


def test_miniature_worktop_does_not_create_negative_frame_sizes(p):
    # A worktop with insufficient space for the legs can still be edited.
    assert not p.preview({"table": {"size": [0.03, 0.5, 0.02]}})["errors"]


def test_scene_undo_redo_follows_active_history_after_reopen_and_transfer(p, tmp_path):
    from virtlab import archive

    assert p.navigate_scene("undo") is None
    initial = p.state()["scene"]["bin"]
    p.edit({"bin": {"position": [0.5, -0.21, 0.05]}})
    position = p.state()["scene"]["bin"]
    p.edit({"bin": {"size": [0.28, 0.18, 0.1]}}, actor="modeler")
    abandoned = p.state()
    p.configure(protocol={"timeout": 14})
    p.configure(reward={"lift": 1.2}, actor="researcher")
    p.configure(simulation={"gravity": -9.8})
    p.navigate_scene("undo")
    assert p.state()["scene"]["bin"] == position
    assert p.state()["protected"] == ["bin.position"]
    p = Project(p.root)
    p.navigate_scene("redo")
    assert p.state()["scene"] == abandoned["scene"]
    p.navigate_scene("undo")
    p.edit({"bin": {"size": [0.26, 0.18, 0.1]}}, actor="modeler")
    assert p.navigate_scene("redo") is None
    p.navigate_scene("undo")
    assert p.state()["scene"]["bin"] == position
    p.navigate_scene("undo")
    assert p.state()["scene"]["bin"] == initial
    assert p.navigate_scene("undo") is None
    assert p.state()["protocol"]["timeout"] == 14
    assert p.state()["simulation"]["gravity"] == -9.8
    assert p.state()["reward"] == {"lift": 1.2}
    assert p.state(abandoned["revision"]) == abandoned

    archive.export(p, tmp_path / "test.vlab")
    archive.unpack(tmp_path / "test.vlab", tmp_path / "copy")
    clone = Project(tmp_path / "copy")
    clone.navigate_scene("redo")
    clone.navigate_scene("redo")
    assert clone.state()["scene"]["bin"] == {**position, "size": [0.26, 0.18, 0.1]}
    assert clone.navigate_scene("redo") is None
    clone.restore_scene(1)
    assert clone.state()["scene"]["bin"] == initial
    clone.navigate_scene("undo")
    assert clone.state()["scene"]["bin"]["size"][0] == 0.26
