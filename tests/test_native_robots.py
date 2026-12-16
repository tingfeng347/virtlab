"""Imported-robot boundaries that must hold across the C ABI."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from virtlab.robots import RobotSession, builtin


def model(tmp_path, worldbody=""):
    path = tmp_path / "test.xml"
    path.write_text(
        f'<mujoco><option timestep="0.00390625"/><worldbody>{worldbody}</worldbody></mujoco>',
        encoding="utf-8",
    )
    return RobotSession(path)


def test_empty_preview_and_schema_one_substep_clock(tmp_path):
    robot = model(tmp_path)
    assert robot.frame()["qpos"] == robot.frame()["ctrl"] == []
    assert not robot.report["visible"] and not robot.report["simulatable"]
    # Old schema-1 recordings use Python's half-to-even rounding at cumulative
    # boundaries, including when the caller asks for a fraction of a physical tick.
    step = robot.dt / 2
    assert robot.step(step)["time"] == 0
    saved = robot.snapshot()
    assert saved["cycle"] == 0 and saved["elapsed"] == step
    frames = [robot.step(step)["time"] for _ in range(7)]
    assert frames == pytest.approx([round(i / 2) * robot.dt for i in range(2, 9)])
    robot.restore(saved)
    assert [robot.step(step)["time"] for _ in range(7)] == frames


def test_pose_is_atomic_and_ball_joint_observations_include_all_components(tmp_path):
    robot = model(
        tmp_path,
        """
        <body><joint name="ball" type="ball"/><geom type="sphere" size=".02"/></body>
        <body pos=".2 0 0"><joint name="x" type="slide" range="-.2 .2"/>
          <joint name="y" type="slide" axis="1 0 0" range="-.1 .1"/><geom type="sphere" size=".02"/>
        </body>
        """,
    )
    frame = robot.pose({"x": 0.01, "y": 0.02})
    assert frame["joints"] == {"ball": [1, 0, 0, 0], "x": 0.01, "y": 0.02}
    for edit in ({"x": 0.1, "y": 0.3}, {"x": 0.05, "y": float("nan")}, {"ball": 0.4}):
        with pytest.raises(ValueError):
            robot.pose(edit)
        assert robot.frame() == frame


def test_reject_invalid_abi_inputs_before_mutating_clock_targets_or_state():
    robot = RobotSession(builtin("mjx_panda"))
    frame = robot.step(0.103, {"joint1": 0.2, "gripper": 0.05})
    point = robot.snapshot()
    for seconds in (0, -0.1, float("nan"), float("inf"), 60.1):
        with pytest.raises(ValueError):
            robot.step(seconds, {"gripper": 0.0})
        assert robot.snapshot() == point
    for patch in (
        {"elapsed": float("inf")},
        {"elapsed": -1.0},
        {"cycle": True},
        {"cycle": (1 << 64) + point["cycle"]},
        {"cycle": -1},
        {"state": [point["state"]]},
        {"state": [0.99, *point["state"][1:]]},
        {"state": [*point["state"][:-1], float("nan")]},
        {"targets": {"joint1": 0.5, "gripper": 0.09}},
    ):
        with pytest.raises(ValueError):
            robot.restore({**point, **patch})
        assert robot.frame() == frame
        assert robot.snapshot() == point
    for patch in ({"time": -1}, {"qvel": []}, {"qpos": [frame["qpos"]]}, {"ctrl": [np.nan] * 8}):
        with pytest.raises(ValueError):
            robot.replay({**frame, **patch})
        assert robot.snapshot() == point
    # The Python boundary must keep non-contiguous inputs alive through the native call.
    state = np.repeat(point["state"], 2)[::2]
    robot.step(0.5, {})
    assert robot.restore({**point, "state": state}) == frame


def test_native_go2_controller_uses_feedback_at_each_physics_tick(monkeypatch):
    robot = RobotSession(builtin("go2_menagerie"))
    control = robot.controller
    start = robot.snapshot()
    initial = {"RR_hip_joint": -0.08, "FL_thigh_joint": 0.9}
    control.targets = initial
    assert control.validate(initial) == initial
    first = control.command(robot.data)
    assert first[control.mapping["RR_hip_joint"]] == pytest.approx(-6.4)
    assert robot.step(robot.dt)["ctrl"] == first.tolist()
    for _ in range(49):
        expected = robot.step(robot.dt)
    robot.restore(start)
    # Stepping a whole host interval must not bounce through a Python callback
    # for each 2 ms control update.
    monkeypatch.setattr(control, "command", lambda *_: pytest.fail("Python callback on native tick"))
    assert robot.step(50 * robot.dt, initial) == expected
    assert robot.snapshot()["targets"] == initial
    assert robot.step(robot.dt, {})["targets"] == {}


def test_sessions_can_advance_in_parallel_without_sharing_commands():
    a = RobotSession(builtin("mjx_panda"))
    b = RobotSession(builtin("mjx_panda"))
    with pytest.raises(ValueError, match="different worlds"):
        a.controller.command(b.data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        close = pool.submit(a.step, 0.6, {"gripper": 0.0})
        open_ = pool.submit(b.step, 0.8, {"gripper": 0.08})
    assert close.result()["gripper"] < 0.002
    assert open_.result()["gripper"] > 0.078
    assert a.snapshot()["elapsed"] == 0.6 and b.snapshot()["elapsed"] == 0.8
    assert a.controller.targets != b.controller.targets
    with pytest.raises(ValueError, match="different worlds"):
        a.controller.reset(b.data)
    a.controller.reset(a.data)
    assert a.controller.targets == {}
    assert a.frame()["time"] == close.result()["time"] and a.frame()["gripper"] == 0.08
