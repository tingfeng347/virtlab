"""Public controller dictionaries must stay live across native simulation calls."""

import pytest

from virtlab.robots import RobotSession, builtin


def test_in_place_targets_drive_commands_frames_and_checkpoints():
    robot = RobotSession(builtin("panda"))
    control = robot.controller
    targets = control.targets
    targets["joint1"] = 0.2
    assert robot.step()["ctrl"][0] == 0.2
    assert control.targets is targets
    targets.update(joint1=0.3, gripper=0.04)
    assert robot.frame()["targets"] == targets
    del targets["joint1"]
    assert control.command(robot.data)[0] == 0
    assert control.command(robot.data)[control.mapping["gripper"]] == pytest.approx(127.5)
    checkpoint = robot.snapshot()
    assert checkpoint["targets"] == {"gripper": 0.04}
    targets |= {"joint1": -0.1}
    assert robot.snapshot()["targets"] == targets
    assert checkpoint["targets"] == {"gripper": 0.04}
    assert targets.pop("joint1") == -0.1
    assert targets.setdefault("joint1", 0.3) == 0.3
    assert robot.step()["ctrl"][0] == 0.3
    robot.step(targets={"joint1": 0.3})
    control.targets.clear()
    assert robot.frame()["targets"] == {}
    assert robot.step()["ctrl"][0] == 0


def test_direct_assignment_aliases_until_successful_replacement():
    robot = RobotSession(builtin("go2_menagerie"))
    control = robot.controller
    supplied = {"RR_hip_joint": -0.08}
    control.targets = supplied
    assert control.targets is supplied
    supplied["RR_hip_joint"] = 0.05
    assert control.command(robot.data)[control.mapping["RR_hip_joint"]] == pytest.approx(4.0)
    saved = robot.snapshot()
    with pytest.raises(ValueError):
        robot.step(targets={"bad": 0})
    with pytest.raises(ValueError):
        robot.restore({**saved, "state": []})
    assert control.targets is supplied
    assert robot.snapshot() == saved
    robot.step(targets=supplied)
    assert control.targets is not supplied
    supplied.clear()
    assert robot.frame()["targets"] == {"RR_hip_joint": 0.05}
    previous = control.targets
    robot.restore(saved)
    previous.clear()
    assert control.targets == {"RR_hip_joint": 0.05}
    for reset in (robot.reset, lambda: control.reset(robot.data)):
        old = control.targets
        reset()
        old["RR_hip_joint"] = 0.1
        assert control.targets == robot.snapshot()["targets"] == {}


def test_invalid_targets_cannot_change_the_native_state():
    robot = RobotSession(builtin("panda"))
    robot.step(targets={"joint1": 0.1})
    control = robot.controller
    targets = control.targets
    saved = robot.snapshot()
    with pytest.raises(TypeError):
        control.targets = None
    for edit in ({"bad": 0}, {"joint1": float("nan")}, {"gripper": 0.09}):
        with pytest.raises(ValueError):
            control.targets = edit
        assert control.targets is targets
        targets.update(edit)
        with pytest.raises(ValueError):
            robot.step()
        assert control.targets is targets
        targets.clear()
        targets.update(saved["targets"])
        assert robot.snapshot() == saved
    assert robot.step()["ctrl"][0] == 0.1
    targets["bad"] = 1
    assert robot.step(targets={})["targets"] == {}


def test_unchanged_targets_are_submitted_only_once(monkeypatch):
    robot = RobotSession(builtin("mjx_panda"))
    runtime = robot._runtime
    encode = runtime.encode
    submissions = []

    def track(overrides):
        submissions.append(dict(overrides))
        return encode(overrides)

    monkeypatch.setattr(runtime, "encode", track)
    active = robot.controller.targets
    active["joint1"] = 0.2
    for _ in range(3):
        assert robot.step()["ctrl"][0] == 0.2
        assert robot.controller.targets is active
        assert robot.snapshot()["targets"] == active
        assert robot.controller.command(robot.data)[0] == 0.2
    robot.controller.targets = {"joint1": 0.4}
    active.clear()
    assert robot.step()["ctrl"][0] == 0.4
    assert submissions == [{"joint1": 0.2}, {"joint1": 0.4}]
