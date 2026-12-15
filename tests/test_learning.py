"""Numerical, provenance and independent held-out physical checks."""

import itertools
import json
from copy import deepcopy

import numpy as np
import pytest

from virtlab.learning import Policy, benchmark, evaluate, load_policy, randomized_scene, train
from virtlab.learning.algorithms import _ppo_clip, bc_update, encode_demos
from virtlab.learning.episodes import Episodes
from virtlab.learning.policy import INTERFACE, KNOTS
from virtlab.physics import default_scene, expert_action


def test_placement_splits_are_disjoint_and_leave_scene_untouched():
    scene = default_scene()
    pristine = deepcopy(scene)
    for seed in range(20):
        for split in ["train", "test"]:
            shifted = randomized_scene(scene, seed, split=split)
            assert shifted == randomized_scene(scene, seed, split=split)
            change = max(
                abs(shifted[key]["position"][i] - pristine[key]["position"][i])
                for key in ["cube", "bin"]
                for i in range(2)
            )
            assert (change <= 0.020001) if split == "train" else (0.02 < change <= 0.03)
    assert scene == pristine


def test_ppo_surrogate_derivative_matches_numeric_gradient_when_clipped():
    samples = np.array([[1.0, -0.2], [-2.0, 2.0], [0.0, 0.2], [2.0, -1.0]])
    advantage = np.array([-0.5, -0.7, 0.8, 0.4])
    mean = np.array([0.2, 0.1])
    old = np.array([0.0, 0.0])

    def f(w):
        return _ppo_clip(w, old, 0.7, samples, advantage)

    numeric = [(f(mean + h)[0] - f(mean - h)[0]) / 2e-6 for h in 1e-6 * np.eye(2)]
    assert np.allclose(numeric, f(mean)[1], atol=1e-7)


def test_bc_learns_commands_instead_of_invoking_a_reference_controller():
    # An intentionally atypical trajectory with a lateral excursion. Ignore
    # an arbitrary privileged cube position, then shift both measured targets.
    demo = []
    for t in [0.0, 1.0, 2.0]:
        obs = {"time": t, "pick": [0.4, 0, 0.02], "place": [0.6, 0, 0.02]}
        action = [0.4 + 0.1 * t, 0.123, 0.19, 0.045]
        demo.append({"obs": obs, "action": action, "cube": [-1, -1, 0]})
    targets, duration = encode_demos([demo], 10)
    w, _loss = bc_update(np.zeros((KNOTS, 5)), targets, {}, 1.0)
    policy = Policy("bc", w, duration)
    moved = {"time": 1.0, "pick": [0.4, 0.1, 0.02], "place": [0.6, 0.1, 0.02]}
    assert policy(moved) == pytest.approx([0.50, 0.223, 0.19, 0.045])
    demo[1]["purpose"] = "evaluation"
    with pytest.raises(ValueError, match="Formal"):
        encode_demos([demo], 10)


def test_reject_incompatible_and_corrupt_policies(tmp_path):
    p = Policy("ppo", np.array([-0.7, 1.1]))
    path = tmp_path / "policy.json"
    p.save(path)
    assert load_policy(path).sha256 == p.sha256
    assert load_policy(p.as_dict()).sha256 == p.sha256
    for bad in [[0, 1, 2], [float("inf"), 0], [float("nan"), 1]]:
        with pytest.raises(ValueError):
            load_policy({**p.as_dict(), "weights": bad})
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy({**p.as_dict(), "interface": {**INTERFACE, "robot": "go2"}})


def test_bad_inputs_are_rejected_before_training(tmp_path):
    with pytest.raises(ValueError, match="requires selected"):
        train("bc", tmp_path)
    with pytest.raises(ValueError, match="does not consume"):
        train("ppo", tmp_path, demos=[[]])
    with pytest.raises(ValueError, match="no trainer checkpoint"):
        train("ppo", tmp_path, resume=True)
    with pytest.raises(ValueError, match="Unknown reward"):
        train("ppo", tmp_path, options={"reward": {"success": 8}})
    with pytest.raises(PermissionError, match="pick"):
        evaluate(expert_action, config={"observations": ["time", "place"]})
    with pytest.raises(ValueError, match="distinct"):
        evaluate(expert_action, seeds=[2, 2])


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
def test_resume_reproduces_uninterrupted_policy_on_physics(tmp_path, algorithm):
    config = {"timeout": 3.8, "frequency": 25}
    demos = None
    if algorithm == "bc":
        demos = [_demonstration(12)]
    args = {"seed": 42, "config": config, "demos": demos, "iterations": 3, "options": {"batch_size": 4}}
    baseline = train(algorithm, tmp_path / "reference", **args)
    directory = tmp_path / "broken"
    first = train(algorithm, directory, **args, callback=lambda _: False)
    assert first["iteration"] == 1
    assert load_policy(directory / first["checkpoint"]).sha256 == first["policy_sha256"]
    with pytest.raises(ValueError, match="changed"):
        train(algorithm, directory, **{**args, "seed": 123}, resume=True)
    resumed = train(algorithm, directory, **args, resume=True)
    assert resumed == baseline
    assert load_policy(directory).sha256 == baseline["policy_sha256"]
    # Tampering with the optimiser must prevent exact continuation.
    checkpoint = directory / resumed["checkpoint"]
    data = json.loads(checkpoint.read_text())
    data["optimizer"] = {"changed": True}
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="corrupt"):
        train(algorithm, directory, **args, resume=True)


def _demonstration(seed):
    from virtlab.physics import PandaWorld

    world = PandaWorld(scene=randomized_scene(None, seed, split="train"), seed=seed)
    frames = []
    while world.time < 10 - 1e-6:
        obs = world.observe()
        action = expert_action(obs)
        frames.append({"obs": obs, "action": action})
        world.step(action)
    assert world.score()["success"]
    frames.append({"obs": world.observe()})
    return frames


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
def test_learning_on_separate_test_tabletops(tmp_path, algorithm):
    demos = [_demonstration(7)] if algorithm == "bc" else None
    metrics = []
    train(algorithm, tmp_path, seed=42, demos=demos, callback=metrics.append)
    assert len(metrics) == (6 if algorithm == "bc" else 8)
    assert all(m["step_unit"] == ("samples" if algorithm == "bc" else "controls") for m in metrics)
    if algorithm == "ppo":
        steps = 0
        for m in metrics:
            rollouts = m["rollouts"]
            steps += sum(row["steps"] for row in rollouts)
            assert m["steps"] == steps
            assert len(rollouts) == m["episodes"]
            assert np.mean([row["reward"] for row in rollouts]) == m["reward"]
            assert np.mean([row["success"] for row in rollouts]) == m["success_rate"]
    summary = benchmark(tmp_path, seeds=[23, 29], record=True)
    before, after = summary["before"], summary["after"]
    assert before["successes"] == 0
    assert after["successes"] == 2
    assert after["policy_sha256"] == metrics[-1]["policy_sha256"]
    for a, b in zip(before["trials"], after["trials"], strict=True):
        assert a["scene_sha256"] == b["scene_sha256"]
        assert b["score"]["lifted"] and b["score"]["released"] and b["score"]["inside"]
        assert b["score"]["stable"] >= 0.5 and not b["score"]["collision"]
        assert b["frames"][0]["time"] == 0 and b["frames"][-1]["time"] == pytest.approx(10)
        assert b["frames"][0]["purpose"] == "evaluation"

    # A mismatched policy cannot inspect the simulator through the evaluator.
    def cheating_policy(obs):
        return obs["cube"]

    with pytest.raises(KeyError, match="cube"):
        Episodes().run(cheating_policy, 23, split="test")


@pytest.mark.integration
def test_gymnasium_repeat_reset_action_timing_and_permissions():
    import gymnasium as gym

    from virtlab.learning.environment import PickPlaceEnv

    allowed = ["time", "pick", "place"]
    with pytest.raises(PermissionError, match="cube"):
        PickPlaceEnv(config={"observations": ["time", "cube"]})
    env = PickPlaceEnv(config={"observations": allowed})
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0, 0, 0])
    initial, _ = env.reset(seed=111)
    assert set(initial) == set(allowed)
    assert env.observation_space.contains(initial)
    obs, _ = env.reset(seed=111)
    assert all(np.array_equal(obs[k], initial[k]) for k in obs)
    with pytest.raises(ValueError, match="gripper"):
        env.step([0.1, 0.2, 0.3, 0.8])
    terminated = False
    while not terminated:
        action = expert_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        assert not truncated
        if not terminated:
            assert not reward and not info
    assert info["is_success"] and reward > 0
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0, 0, 0])
    env.close()


@pytest.mark.integration
def test_evaluation_keeps_truth_out_of_the_policy_and_timestamps_actions():
    allowed = ["time", "pick", "place"]

    def policy(obs):
        assert set(obs) == set(allowed)
        action = expert_action(obs)
        obs["pick"][0] = 123.0
        return action

    result = evaluate(policy, seeds=[123], config={"observations": allowed})
    assert result["successes"] == 1
    assert result["mean_success_time"] <= 10
    assert result["failures"] == {}
    frames = result["trials"][0]["frames"]
    assert all(f["obs"]["pick"][0] != 123.0 for f in frames)
    assert all(set(f["obs"]) == set(allowed) for f in frames)
    assert all(a["effective"] == b["time"] for a, b in itertools.pairwise(frames))
    assert frames[-1]["action"] is None
