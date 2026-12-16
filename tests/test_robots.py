import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from virtlab.robots import RobotSession, builtin, import_robot, inspect_robot


@pytest.mark.parametrize(("name", "front_right"), [("go2", 0), ("go2_menagerie", 3)])
def test_go2_addresses_stand_and_hold(name, front_right):
    session = RobotSession(builtin(name))
    report = session.report
    json.dumps(report, allow_nan=False)
    assert report["kind"] == "go2"
    assert session.model.camera("viewport").id >= 0
    assert report["visible"] and report["simulatable"] and report["verified"]
    assert len(report["joints"]) == len(report["actuators"]) == 12
    assert report["mapping"]["FR_hip_joint"] == front_right
    assert report["actuators"][front_right]["joint"] == "FR_hip_joint"
    # The same single-channel command must hit the same physical leg regardless of XML order.
    frame = session.step(session.dt, {"FR_hip_joint": 0.1})
    np.testing.assert_equal(frame["ctrl"], np.eye(12)[front_right] * 8)
    assert frame["joints"]["FR_hip_joint"] == session.data.joint("FR_hip_joint").qpos[0]
    if name == "go2":
        assert frame["joints"]["FR_hip_joint"] == frame["sensors"][0]
    start = session.reset()
    frames = session.rollout(4, 0.05)
    assert len(frames) == 81 and frames[0] == start
    assert frames[-1]["time"] == pytest.approx(4)
    assert start["height"] < 0.18
    for frame in frames[-40:]:
        assert 0.30 < frame["height"] < 0.34
        assert frame["feet"] == ["FL", "FR", "RL", "RR"]
        assert abs(frame["qpos"][3]) > 0.99
    assert max(map(abs, frames[-1]["qvel"])) < 0.01
    assert report["trial"]["height_span"] < 0.001


@pytest.mark.parametrize(("name", "native"), [("panda", 255.0), ("mjx_panda", 0.04)])
def test_panda_same_opening_with_different_actuator_units(name, native):
    session = RobotSession(builtin(name))
    report = session.report
    assert report["visible"] and report["simulatable"] and report["verified"]
    assert report["trial"]["hand_displacement"] > 0.08
    assert report["trial"]["closed"] < 0.001
    assert report["trial"]["opened"] > 0.079
    for opening in (0.0, 0.04, 0.08):
        frame = session.step(0.7, {"gripper": opening})
        assert frame["ctrl"][report["mapping"]["gripper"]] == pytest.approx(native * opening / 0.08)
        assert frame["gripper"] == pytest.approx(opening, abs=0.001)
        assert frame["joints"]["finger_joint1"] == pytest.approx(opening / 2, abs=0.001)
    before = session.frame()
    for invalid in ({"gripper": 0.2}, {"joint1": float("nan")}, {"bad": 0.0}):
        with pytest.raises(ValueError):
            session.step(0.1, invalid)
        assert session.frame() == before


@pytest.mark.parametrize(
    ("name", "element", "field"),
    [("panda", "actuator1", "ctrlrange"), ("mjx_panda", "joint1", "range")],
)
def test_panda_probe_respects_limits_without_clipping_commands(tmp_path, name, element, field):
    path = Path(import_robot(builtin(name), tmp_path)["path"])
    robot = ET.parse(path)
    limit = robot.find(f".//*[@name='{element}']")
    limit.set(field, "-0.16 0.16")
    robot.write(path)
    session = RobotSession(path)
    assert session.report["simulatable"] and session.report["verified"]
    assert session.report["trial"]["hand_displacement"] > 0.04
    before = session.snapshot()
    with pytest.raises(ValueError, match="joint1: target outside"):
        session.step(targets={"joint1": 0.18})
    assert session.snapshot() == before

    # A valid model with too little travel still has to fail the motion test.
    limit.set(field, "-0.02 0.02")
    robot.write(path)
    report = inspect_robot(path)
    assert report["simulatable"] and not report["verified"]
    assert report["trial"]["hand_displacement"] <= 0.04


@pytest.mark.parametrize("name", ["go2", "go2_menagerie", "panda", "mjx_panda"])
def test_restore_same_control_and_intervene(name):
    session = RobotSession(builtin(name))
    go2 = name.startswith("go2")
    action = {"FR_hip_joint": 0.05} if go2 else {"gripper": 0.02}
    at_branch = session.step(0.601, action)
    checkpoint = json.loads(json.dumps(session.snapshot(), allow_nan=False))
    expected = session.step(0.17)
    session.replay(at_branch)
    with pytest.raises(ValueError, match="Replay"):
        session.step()
    with pytest.raises(ValueError, match="Replay"):
        session.snapshot()
    assert session.restore(checkpoint) == at_branch
    assert session.step(0.17) == expected
    session.restore(checkpoint)
    changed = session.step(0.17, {})
    assert changed["time"] == expected["time"]
    assert changed["qpos"] != expected["qpos"]
    for invalid in (
        {**checkpoint, "state": []},
        {**checkpoint, "engine": "0"},
        {k: v for k, v in checkpoint.items() if k != "targets"},
        {**checkpoint, "cycle": 99},
    ):
        with pytest.raises(ValueError):
            session.restore(invalid)
        assert session.frame() == changed


def test_missing_controller_preserves_editing_and_structural_limits(tmp_path):
    path = tmp_path / "swing.urdf"
    path.write_text("""<robot name="swing">
      <link name="base"><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
      <link name="arm">
        <inertial><mass value=".2"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial>
        <visual><geometry><sphere radius=".04"/></geometry></visual>
        <collision><geometry><sphere radius=".04"/></geometry></collision>
      </link>
      <joint name="hinge" type="revolute">
        <origin xyz="0 0 .1"/><parent link="base"/><child link="arm"/>
        <axis xyz="0 1 0"/><limit lower="-.3" upper=".4" effort="4" velocity="1"/>
      </joint>
    </robot>""")
    imported = import_robot(path, tmp_path / "project")
    path.unlink()
    assert imported["format"] == "URDF"
    assert imported["visible"] and imported["simulatable"]
    assert not imported["verified"] and not imported["controller"]
    assert imported["joints"][0]["axis"] == [0, 1, 0]
    assert imported["joints"][0]["range"] == [-0.3, 0.4]
    session = RobotSession(imported["path"])
    assert session.digest == imported["digest"]
    assert session.pose({"hinge": 0.25})["joints"]["hinge"] == 0.25
    with pytest.raises(ValueError, match="hinge"):
        session.pose({"hinge": 0.5})
    with pytest.raises(ValueError, match="verified"):
        session.step(0.1, {"hinge": 0.2})


def test_invalid_controller_mappings_and_input_ranges_never_get_verified(tmp_path):
    imported = import_robot(builtin("go2"), tmp_path)
    path = Path(imported["path"])
    assert (path.parent / "LICENSE.menagerie").exists()
    robot = ET.parse(path)
    motor_a, motor_b = robot.find("actuator")[0], robot.find("actuator")[3]
    motor_a.attrib["joint"], motor_b.attrib["joint"] = motor_b.attrib["joint"], motor_a.attrib["joint"]
    robot.write(path)
    report = inspect_robot(path)
    assert report["visible"] and report["simulatable"] and not report["verified"]
    assert any("FR_hip_joint" in problem and "FL_hip" in problem for problem in report["warnings"])
    path = Path(import_robot(builtin("mjx_panda"), tmp_path)["path"])
    robot = ET.parse(path)
    robot.find("actuator")[-1].set("ctrlrange", "0 255")
    robot.write(path)
    report = inspect_robot(path)
    assert not report["verified"]
    assert any("finger_joint1" in problem for problem in report["warnings"])


def test_import_options_and_rejected_inputs_are_reported_before_copy(tmp_path):
    path = builtin("go2")
    for options in ({"unit": "mm"}, {"up": "Y"}, {"guard": lambda p: False}):
        report = inspect_robot(path, **options)
        assert not report["visible"] and report["errors"]
        with pytest.raises((ValueError, PermissionError)):
            import_robot(path, tmp_path / "never", **options)
    assert not (tmp_path / "never").exists()
    report = inspect_robot(path, collisions=False)
    assert report["visible"] and not report["simulatable"] and not report["verified"]
    report = inspect_robot(path, limits=False)
    assert report["visible"] and not report["verified"]
    assert all(j["range"] is None for j in report["joints"])
