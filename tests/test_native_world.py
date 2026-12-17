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
    sample = dict(
        height=0.1, gap=0.04, inside=False, speed=0, error=0, work=0, dt=0.02, stable_time=0.02
    )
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


def test_independent_clocks_and_controller_memory_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    worlds = [PandaWorld(seed=seed, config={"frequency": hz}) for seed, hz in [(71, 37), (42, 60)]]
    starts = [world.snapshot() for world in worlds]

    def run(world):
        for _ in range(4 * world.frequency):
            obs = world.step(world.expert())
            assert obs["time"] == world.time
        assert world.time == pytest.approx(4)
        return world.snapshot()

    reference = [run(world) for world in worlds]
    for world, saved in zip(worlds, starts):
        world.restore(saved)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, worlds)) == reference
    assert worlds[0].cycle == 148
    assert worlds[1].cycle == 240


def test_parallel_cold_drives_retain_their_borrowed_engine(monkeypatch):
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from functools import lru_cache
    from threading import Barrier

    import mujoco as mj

    from virtlab.physics import control, native
    from virtlab.physics._world import WorldSession
    from virtlab.physics.model import compile_model
    from virtlab.physics.scoring import contact_flags
    from virtlab.physics.world import DEFAULT_CONFIG

    scene = default_scene()
    models = [compile_model(scene)[0] for _ in range(2)]
    barrier, references = Barrier(2), []

    def cold_load():
        result = native._load.__wrapped__()
        references.append(weakref.ref(result[2]))
        # lru_cache permits duplicate concurrent first calls. Ensure both
        # native borrowers receive a distinct table before either is cached.
        barrier.wait(timeout=10)
        return result

    monkeypatch.setattr(control, "_load", cold_load)
    api = lru_cache(maxsize=1)(control._api.__wrapped__)
    monkeypatch.setattr(control, "_api", api)
    with ThreadPoolExecutor(max_workers=2) as pool:
        drives = list(pool.map(control.PandaDrive, models))
    gc.collect()
    assert api.cache_info().currsize == 1
    assert len(references) == 2
    # Check ownership before entering C++: a missing owner would otherwise
    # dereference freed storage and make the regression process unsafe.
    assert all(reference() is not None for reference in references)
    for model, drive in zip(models, drives, strict=True):
        runtime = native.Runtime(model, mj.MjData(model), contact_flags(model))
        session = WorldSession(runtime, drive)
        session.reset(
            DEFAULT_CONFIG,
            scene,
            np.asarray(scene["cube"]["size"]) / 2,
            np.asarray(scene["bin"]["size"]) / 2,
            np.random.default_rng(7),
        )
        assert session.step([0.4, 0.0, 0.2, 0.04]).time == 0.02


def test_native_checkpoint_admission_is_atomic():
    from copy import deepcopy

    world = PandaWorld(config={"frequency": 60})
    world.step(world.expert())
    saved = world.snapshot()
    for key in ("memory", "action", "pick", "place", "state"):
        broken = deepcopy(saved)
        broken[key][-1] = float("inf")
        with pytest.raises(ValueError, match="replay only"):
            world.restore(broken)
        assert world.snapshot() == saved
    for change in ({"energy": float("nan")}, {"release_valid": True, "released": False}):
        broken = deepcopy(saved)
        broken["evaluation"].update(change)
        with pytest.raises(ValueError, match="replay only"):
            world.restore(broken)
        assert world.snapshot() == saved


def test_native_time_rounds_as_recorded_at_decimal_boundaries():
    world = PandaWorld()
    # Multiplying by 1e12 loses the low bit on these real MuJoCo times.
    for t in (6.5599999999995, 3.8066666666665, 8.4759999999995, 10.0):
        world.data.time = t
        assert world.observe()["time"] == round(t, 12)


def test_combined_step_frame_captures_contacts_without_double_stepping():
    first = PandaWorld(seed=23)
    second = PandaWorld(seed=23)
    # Force a buffer resize on the first contact. The frame must be re-read
    # without advancing the world again.
    second._session._pairs = np.empty((0, 2), dtype=np.int32)
    frames = []
    for _ in range(500):
        command = first.expert()
        first.step(command)
        frames.append(second.step_frame(command))
        assert frames[-1] == first.frame() == second.frame()
    assert frames[0]["time"] == 0.02
    assert second.cycle == first.cycle == 500
    assert first.snapshot() == second.snapshot()
    assert "bin:cube" in frames[-1]["contacts"]
    assert frames[0]["qpos"] != frames[-1]["qpos"]


def test_failed_layout_reset_restores_live_world_and_continuation(monkeypatch):
    from copy import deepcopy

    world = PandaWorld(seed=3)
    for _ in range(205):
        world.step(world.expert())
    saved, frame = world.snapshot(), world.frame()
    events, work = world.runtime.events.value, world.runtime.work.value
    expected = PandaWorld()
    expected.restore(saved)

    scene = deepcopy(world.scene)
    scene["cube"]["position"][2] = 1.2  # Behind the overhead marker camera.
    scene["bin"]["position"][0] += 0.06
    with pytest.raises(ValueError, match="overhead"):
        world.reset(seed=10, scene=scene, config={"gravity": -1.0, "timestep": 0.001})
    assert world.snapshot() == saved
    assert world.frame() == frame
    assert world.runtime.events.value == events
    assert world.runtime.work.value == work
    assert world.model.opt.timestep == 0.002
    assert world.model.opt.gravity[2] == -9.81
    np.testing.assert_array_equal(world.model.body("bin").pos, saved["scene"]["bin"]["position"])

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "solve", lambda *args: np.full(6, np.nan))
        with pytest.raises(ValueError, match="inverse kinematics"):
            world.reset(seed=11)
    assert world.snapshot() == saved
    assert world.frame() == frame
    for _ in range(100):
        assert world.step_frame(world.expert()) == expected.step_frame(expected.expert())


def test_invalid_marker_noise_and_geometry_rejected_before_reset():
    world = PandaWorld()
    saved = world.snapshot()

    class Noise:
        @staticmethod
        def normal(*args, **kwargs):
            return [0.0, 0.0, np.inf, 0.0]

    with pytest.raises(ValueError, match="Non-finite"):
        world._session.reset(world.config, world.scene, world.half_cube, world.half_bin, Noise())
    with pytest.raises(ValueError, match="geometry"):
        world._session.reset(
            world.config, world.scene, world.half_cube, [0.12, 0.008, 0.05], np.random.default_rng(8)
        )
    assert world.snapshot() == saved


def test_ik_interrupts_reach_the_caller_without_advancing_or_corrupting_a_demo(tmp_path, monkeypatch):
    from virtlab.project import Project
    from virtlab.runs import Episode

    project = Project.create(tmp_path / "manual")
    demo = Episode(project, kind="demo", action_source="manual")
    world = demo.world
    command = [0.34, 0.08, 0.12, 0.03]
    saved = world.snapshot()
    reference = PandaWorld()
    reference.restore(saved)

    def interrupt(*args):
        raise KeyboardInterrupt("cancelled")

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "solve", interrupt)
        for attempt in (
            lambda: demo.step(command),
            lambda: world.step(command),
            lambda: world.reset(seed=5),
            lambda: world.drive.solve(command),
        ):
            with pytest.raises(KeyboardInterrupt, match="cancelled"):
                attempt()
            assert world.snapshot() == saved
            assert len(demo.frames) == 1 and "action" not in demo.frames[0]

    demo.step(command)
    reference.step(command)
    assert world.snapshot() == reference.snapshot()
    assert project.run(demo.save())["frames"][0]["action"] == command
