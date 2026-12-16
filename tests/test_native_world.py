"""Acceptance checks at the native world boundary, independent of GUI and training."""

import numpy as np
import pytest

from virtlab.physics import PandaWorld, default_scene
from virtlab.physics.model import BIN_FLOOR, BIN_WALL
from virtlab.physics.scoring import BOTH, FLOOR, LEFT, RIGHT, Evaluation, location


def test_oriented_containment_against_all_eight_corners():
    scene = default_scene()
    scene["cube"]["rotation"] = [13, 21, 31]
    scene["bin"]["rotation"] = [4, -16, 51]
    world = PandaWorld(scene=scene)
    offsets = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, 8).T * world.half_cube
    box, cube = world.data.body("bin"), world.data.body("cube")
    axes = box.xmat.reshape(3, 3)
    corners = offsets @ cube.xmat.reshape(3, 3).T @ axes
    hi = world.half_bin - [BIN_WALL, BIN_WALL, 0] + 1e-5
    lo = -hi.copy()
    lo[2] = -world.half_bin[2] + BIN_FLOOR - 0.003
    for axis in range(3):
        for bound in (lo[axis] - corners[:, axis].min(), hi[axis] - corners[:, axis].max()):
            for margin in (-1e-5, 1e-5):
                centre = np.zeros(3)
                centre[axis] = bound + margin
                cube.xpos[:] = box.xpos + axes @ centre
                inside, error = location(world.data, world.half_cube, world.half_bin)
                assert inside == bool(np.all(centre + corners >= lo) and np.all(centre + corners <= hi))
                assert error == pytest.approx(np.linalg.norm(centre[:2]), abs=1e-14)


def test_disjoint_finger_contacts_do_not_qualify_as_a_lift():
    task = Evaluation(initial_z=0.02)
    sample = dict(height=0.1, gap=0.04, inside=False, speed=0, error=0, work=0, dt=0.02, stable_time=0.02)
    task.update(**sample, events=LEFT | RIGHT, time=0.02)
    assert task.score(10)["reason"] == "no_grasp"
    task.update(**sample, events=BOTH, time=0.04)
    assert task.score(10)["reason"] == "not_released"
    sample.update(gap=0.047, inside=True)
    task.update(**sample, events=FLOOR, time=0.06)
    assert not task.released
    sample.update(gap=0.048, speed=0.012)
    task.update(**sample, events=FLOOR, time=0.08)
    assert task.score(10)["reason"] == "unstable"
    sample.update(speed=0.011)
    task.update(**sample, events=FLOOR, time=0.10)
    assert task.score(10)["success"]


def test_native_control_fault_preserves_kinematic_and_simulator_memory(monkeypatch):
    world = PandaWorld()
    saved = world.snapshot()

    def fail_solve(*args):
        raise np.linalg.LinAlgError("injected failure")

    monkeypatch.setattr(np.linalg, "solve", fail_solve)
    with pytest.raises(ValueError, match="inverse kinematics"):
        world.step([0.2, 0.12, 0.2, 0.05])
    assert world.snapshot() == saved


def test_empty_model_accepts_zero_controls_and_no_joint_state():
    import mujoco as mj

    from virtlab.physics.native import Runtime

    model = mj.MjModel.from_xml_string("<mujoco/>")
    runtime = Runtime(model, mj.MjData(model))
    saved = runtime.capture()
    assert runtime.step([], 0, 50) == 10
    runtime.restore(saved)
    assert runtime.capture() == saved
