"""Contact, observation and restart invariants on the real MuJoCo backend."""

import json
import math

import mujoco as mj
import numpy as np
import pytest

from virtlab.physics import PandaWorld, default_scene
from virtlab.physics.native import Runtime
from virtlab.physics.scoring import BOTH, COLLISION, FLOOR, Evaluation
from virtlab.robots import builtin


@pytest.fixture(scope="module")
def tabletop():
    return PandaWorld()


@pytest.mark.parametrize("model", ["panda", "mjx_panda"])
def test_grasp_and_place_on_independent_layouts(model):
    world = PandaWorld(model_path=builtin(model))
    rng = np.random.default_rng(41091)
    for seed in (0, 7, 113):
        scene = default_scene()
        for key in ("cube", "bin"):
            xy = scene[key]["position"][:2]
            scene[key]["position"][:2] = (rng.uniform(-0.03, 0.03, 2) + xy).tolist()
        world.reset(seed, scene)
        observed = world.observe()
        assert set(observed) == {"time", "joints", "ee", "grip", "pick", "place"}
        assert 0 < np.linalg.norm(np.subtract(world.frame()["cube"], observed["pick"])) < 0.002
        for _ in range(210):
            world.step(world.expert())
        frame = world.frame()
        assert frame["time"] == pytest.approx(4.2)
        assert frame["cube"][2] > 0.11
        assert frame["grip"] == pytest.approx(0.04, abs=0.003)
        assert world.score()["touch"] and world.score()["lifted"]
        assert not world.score()["success"]
        assert observed["pick"] == world.observe()["pick"]  # No live pose feed.
        for _ in range(290):
            world.step(world.expert())
        result = world.score()
        assert result["success"] and result["inside"] and result["released"]
        assert result["stable"] >= 0.5 and result["energy"] > 0
        assert "bin:cube" in world.frame()["contacts"]
        json.dumps(world.snapshot(), allow_nan=False)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("idle", "no_grasp"), ("hold", "not_released"), ("drop", "outside_bin"), ("rim", "rim_collision")],
)
def test_physical_failure_reasons(tabletop, mode, reason):
    world = tabletop
    world.reset(0, default_scene(), {"place_offset": [0, 0.09] if mode == "rim" else [0, 0]})
    for _ in range(500):
        command = world.action.copy() if mode == "idle" else world.expert()
        if mode == "hold" and world.time >= 6.6:
            command[3] = 0.0
        if mode == "drop" and world.time >= 4.4:
            command[3] = 0.08
        world.step(command)
    assert not world.score()["success"]
    assert world.score()["reason"] == reason


def test_reward_cannot_replace_lift_release_stability_or_collision_check():
    task = Evaluation(initial_z=0.02)

    def sample(t, events, *, z=0.028, inside=True, gap=0.075):
        task.update(
            height=z,
            events=events,
            gap=gap,
            inside=inside,
            speed=0.0,
            error=0,
            work=0.1,
            dt=0.1,
            time=t,
            stable_time=0.5,
        )

    # A push into the bin without a preceding two-finger lift is not a grasp.
    for i in range(7):
        sample(i * 0.1, FLOOR)
    assert not task.score(10)["success"]
    sample(1.0, BOTH, z=0.09, gap=0.04, inside=False)
    for i in range(6):
        sample(2 + i * 0.1, BOTH | FLOOR, gap=0.04)
    assert task.score(10)["reason"] == "not_released"
    for i in range(4):
        sample(3 + i * 0.1, FLOOR)
    assert task.score(10)["reason"] == "unstable"
    sample(3.4, 0, inside=False)
    assert not task.stable
    for i in range(5):
        sample(4 + i * 0.1, FLOOR)
    assert task.score(10)["success"]
    assert task.score(4)["reason"] == "timeout"
    # A bounce or collision invalidates even a previously stable placement.
    sample(5, 0, z=0.15, inside=False)
    assert not task.score(10)["success"]
    sample(5.1, COLLISION)
    for i in range(8):
        sample(5.2 + i * 0.1, FLOOR)
    assert task.score(10)["reason"] == "rim_collision"


def test_clock_checkpoint_and_branch_are_independent(tabletop):
    w = tabletop
    w.reset(82, default_scene(), {"frequency": 60, "place_offset": [0, 0.09]})
    for i in range(228):
        w.step(w.expert())
        assert abs(w.time - (i + 1) / 60) <= 0.001001
    checkpoint = json.loads(json.dumps(w.snapshot()))
    assert w.time == pytest.approx(3.8)
    a = w.rng.normal()
    for _ in range(372):
        w.step(w.expert())
    expected = w.snapshot()
    w.restore(checkpoint)
    assert w.rng.normal() == a
    for _ in range(372):
        w.step(w.expert())
    assert w.snapshot() == expected
    assert w.score()["collision"]
    w.restore(checkpoint)
    w.config["place_offset"] = [0, 0.05]
    for _ in range(372):
        w.step(w.expert())
    assert w.score()["success"] and w.time == pytest.approx(10)
    assert checkpoint["config"]["place_offset"] == [0, 0.09]


def test_corrupt_checkpoint_rejected_without_losing_live_state(tabletop):
    w = tabletop
    w.reset(0, default_scene(), {})
    w.step(w.expert())
    cp = w.snapshot()
    for invalid in (
        {**cp, "state": cp["state"][:-1]},
        {**cp, "engine": "wrong"},
        {k: v for k, v in cp.items() if k != "memory"},
        {**cp, "cycle": 0},
        {**cp, "pick": [float("inf"), 0, 0]},
        {**cp, "rng": {}},
        {**cp, "evaluation": {}},
    ):
        with pytest.raises(ValueError, match="replay only"):
            w.restore(invalid)
        assert w.snapshot() == cp
    with pytest.raises(ValueError):
        w.step([math.nan, 0, 0, 0])
    assert w.snapshot() == cp


def test_native_validates_inputs_before_stepping(tabletop):
    w = tabletop
    w.reset(0, default_scene(), {})
    original = w.runtime.capture()
    for control, frequency in (([], 50), ([np.nan] * 8, 50), (w.data.ctrl, 1000)):
        with pytest.raises(ValueError):
            w.runtime.step(control, 0, frequency)
        assert w.runtime.capture() == original
    with pytest.raises(ValueError):
        Runtime(mj.MjModel.from_xml_string("<mujoco/>"), w.data)
    for config in (
        {"frequency": -1},
        {"gravity": float("nan")},
        {"timestep": 0.05},
        {"pick_offset": [0]},
    ):
        with pytest.raises(ValueError):
            w.reset(config=config)
        assert w.runtime.capture() == original


def test_box_geometry_and_persistent_transforms(tabletop):
    scene = default_scene()
    scene["bin"]["position"][1] = -0.17
    scene["bin"]["size"][0] += 0.04
    scene["extra"] = {**scene["cube"], "position": [0.68, 0.12, 0.02], "mass": 0.16}
    w = tabletop
    w.reset(0, scene, {})
    np.testing.assert_allclose(w.data.body("bin").xpos, [0.53, -0.17, 0.05])
    np.testing.assert_allclose(w.model.geom("bin_floor").size, [0.14, 0.09, 0.004])
    assert w.model.body("extra").mass[0] == pytest.approx(0.16)
    cp = w.snapshot()
    w.reset(5, default_scene(), {})
    w.restore(cp)
    assert w.snapshot() == cp


def test_visual_details_leave_task_dynamics_and_calibration_unchanged(monkeypatch):
    from virtlab.physics import model

    polished = PandaWorld()
    reference = model._geom

    def no_trim(*args, **kwargs):
        if not kwargs.get("visual"):
            return reference(*args, **kwargs)

    monkeypatch.setattr(model, "_geom", no_trim)
    plain = PandaWorld()
    assert polished.model.ngeom > plain.model.ngeom
    for name in ("bin_0_-1_rim", "hand_stud_1_1", "table_1_top_y"):
        trim = polished.model.geom(name)
        assert trim.group[0] == 2 and not trim.contype[0] and not trim.conaffinity[0]
    for attr in ("cam_fovy", "cam_pos", "cam_quat", "body_mass", "body_inertia"):
        np.testing.assert_array_equal(getattr(polished.model, attr), getattr(plain.model, attr))
    for step in range(500):
        command = plain.expert()
        assert polished.step(command) == plain.step(command)
        if step in (0, 189, 209, 340, 499):
            assert polished.frame() == plain.frame()
            assert polished.snapshot() == plain.snapshot()
    assert polished.score()["success"]


def test_release_checkpoint_preserves_the_scoring_rule_and_attempt():
    from copy import deepcopy

    world = PandaWorld()

    def toss():
        action = world.expert()
        if world.time >= 6:
            action[2:] = [0.21, 0.08]
        world.step(action)

    for _ in range(304):
        toss()
    saved = world.snapshot()
    assert saved["evaluation"]["released"] and not saved["evaluation"]["release_valid"]
    for _ in range(196):
        toss()
    expected = world.score()
    assert expected["inside"] and expected["reason"] == "early_release"
    world.restore(saved)
    for _ in range(196):
        toss()
    assert world.score() == expected
    for section, key in (("config", "release_in_bin"), ("evaluation", "release_valid")):
        broken = deepcopy(saved)
        del broken[section][key]
        with pytest.raises(ValueError, match="Incompatible"):
            world.restore(broken)
        assert world.score() == expected

    # A branch from an older recorded run must retain its own rules.
    legacy = deepcopy(saved)
    legacy["version"] = 1
    del legacy["config"]["release_in_bin"]
    del legacy["evaluation"]["release_valid"]
    world.restore(legacy)
    for _ in range(196):
        toss()
    assert world.score()["success"] and world.config["release_in_bin"] is False
    assert "release_valid" not in legacy["evaluation"]
