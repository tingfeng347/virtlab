"""Compatibility of the interactive Python controls with the native Panda session."""

import numpy as np
import pytest

from virtlab.physics import PandaWorld


def test_live_deadline_changes_the_verdict_before_and_after_restore():
    world = PandaWorld(seed=0)
    world.config["place_offset"] = [0, 0.05]
    for _ in range(500):
        world.step(world.expert())
    assert world.score()["success"]
    world.config["timeout"] = 1.0
    saved = world.snapshot()
    assert world.score()["reason"] == "timeout"
    restored = PandaWorld()
    restored.restore(saved)
    assert restored.score() == world.score()
    world.config["timeout"] = 10.0
    assert world.score()["success"]
    world.restore(saved)
    assert world.score() == restored.score()


@pytest.mark.parametrize("record", [False, True])
def test_live_stability_and_release_rules_apply_on_the_next_step(record):
    world = PandaWorld(config={"place_offset": [0, 0.05]})
    advance = world.step_frame if record else world.step
    world.config["stable_time"] = 8.0
    for _ in range(500):
        advance(world.expert())
    assert world.score()["reason"] == "unstable"
    world.reset(config={})
    world.config["release_in_bin"] = False
    for _ in range(500):
        action = world.expert()
        if world.time >= 6:
            action[2:] = [0.21, 0.08]
        advance(action)
    assert world.score()["success"]


def test_debug_edits_reach_native_observations_commands_and_checkpoint():
    world = PandaWorld()
    world.frequency = 25
    old_pick = world.pick
    old_pick[0] = 0.456
    world.place[0] = 0.654
    world.action[:] = [0.1, 0.2, 0.3, 0.01]
    task = world.evaluation
    task.collision = True
    world.drive.memory[0] = 0.09
    assert world.observe()["pick"][0] == 0.456
    assert world.observe()["place"][0] == 0.654
    assert world.frame()["action"] == [0.1, 0.2, 0.3, 0.01]
    assert world.score()["reason"] == "rim_collision"
    saved = world.snapshot()
    assert saved["memory"][0] == 0.09
    assert saved["config"]["frequency"] == 25
    assert saved["evaluation"]["collision"]
    assert saved["pick"][0] == 0.456
    assert saved["place"][0] == 0.654
    other = PandaWorld()
    other.restore(saved)
    result = world.step_frame(world.expert())
    assert result["time"] == 0.04
    assert result == other.step_frame(other.expert())
    assert task.energy == world.score()["energy"] > 0
    world.restore(saved)
    old_pick[0] = 0.5
    task.collision = False
    assert world.snapshot() == saved
    world.reset()
    assert not world.evaluation.collision
    assert world.observe()["pick"][0] != 0.456


def test_geometry_views_drive_the_same_scoring_bounds_as_before():
    world = PandaWorld(config={"place_offset": [0, 0.05]})
    initial = world.snapshot()
    assert "scoring_bounds" not in initial
    world.half_bin[0] = 0.018
    changed = world.snapshot()
    world.restore(initial)
    assert world.snapshot() == initial
    assert world.half_bin[0] == 0.12
    world.restore(changed)
    assert world.snapshot() == changed
    broken = world.snapshot()
    broken["scoring_bounds"]["cube"][0] = 0
    with pytest.raises(ValueError, match="geometry"):
        world.restore(broken)
    assert world.snapshot() == changed
    for _ in range(500):
        world.step(world.expert())
    assert world.score()["reason"] == "outside_bin"


def test_invalid_debug_edits_do_not_advance_or_partially_replace_state():
    world = PandaWorld()
    saved = world.snapshot()
    action = world.expert()
    world.pick[0] = 0.456
    world.evaluation.energy = np.nan
    with pytest.raises(ValueError):
        world.step_frame(action)
    assert world._session.snapshot()["pick"] == saved["pick"]
    assert world.cycle == 0
    world.restore(saved)
    world.config["release_in_bin"] = 1
    with pytest.raises(ValueError):
        world.step(action)
    world.config["release_in_bin"] = True
    world.drive.memory[0] = np.inf
    world.pick[0] = 0.456
    with pytest.raises(ValueError):
        world.step(action)
    assert world._session.snapshot()["pick"] == saved["pick"]
    world.restore(saved)
    assert world.snapshot() == saved


def test_control_rate_changes_restore_each_clock_segment_exactly():
    import json

    world = PandaWorld(seed=7)
    for hz, cycles in ((50, 7), (25, 9), (60, 13), (37, 11)):
        world.frequency = hz
        for _ in range(cycles):
            world.step(world.expert())
    saved = json.loads(json.dumps(world.snapshot()))
    assert saved["control_rates"] == [[7, 50], [16, 25], [29, 60]]
    restored = PandaWorld()
    restored.restore(saved)
    assert restored.snapshot() == saved
    for _ in range(14):
        assert world.step_frame(world.expert()) == restored.step_frame(restored.expert())
    assert world.snapshot() == restored.snapshot()
    before = restored.snapshot()
    for bad in ([], [[1, 0]], [[7, 25]], [[41, 50]], [[7, 50], [6, 25]], [[7.5, 50]]):
        with pytest.raises(ValueError, match="checkpoint"):
            restored.restore({**saved, "control_rates": bad})
        assert restored.snapshot() == before
    restored.reset()
    assert "control_rates" not in restored.snapshot()


def test_rate_selection_before_a_step_does_not_add_empty_segments():
    world = PandaWorld()
    world.step(world.expert())
    world.frequency = 25
    first = world.snapshot()
    world.frequency = 60
    second = world.snapshot()
    assert first["control_rates"] == second["control_rates"] == [[1, 50]]
    world.frequency = 50
    assert "control_rates" not in world.snapshot()
    world.restore(second)
    assert world.step(world.expert())["time"] == 0.038
