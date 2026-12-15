"""Exercise the different last bits observed on macOS and Linux ARM64."""

from __future__ import annotations

import importlib
import math
from copy import deepcopy

import numpy as np
import pytest

from virtlab.archive import _same_layout
from virtlab.learning import load_policy, randomized_scene, train
from virtlab.learning.algorithms import encode_demos
from virtlab.learning.storage import read

trainer = importlib.import_module("virtlab.learning.train")


def trajectory():
    return [
        {
            "obs": {"time": t, "pick": [0.4, 0, 0.02], "place": [0.6, 0, 0.02]},
            "action": [0.4 + 0.1 * t, 0.0, 0.19, 0.075],
        }
        for t in (0.0, 0.01, 0.5, 1.0)
    ]


def test_only_generated_xy_offsets_are_tolerant():
    sample = randomized_scene(None, 102)
    original = deepcopy(sample)
    other = deepcopy(sample)
    other["cube"]["position"][1] = math.nextafter(sample["cube"]["position"][1], 0)
    assert _same_layout(other, sample)
    assert sample == original
    for name in ("bin", "cube"):
        for axis in range(3):
            changed = deepcopy(other)
            changed[name]["position"][axis] += 1e-13 if axis < 2 else 1e-16
            assert not _same_layout(changed, sample)
        changed = deepcopy(other)
        changed[name]["size"][0] = math.nextafter(changed[name]["size"][0], 0)
        assert not _same_layout(changed, sample)


def test_bc_resume_uses_source_samples_before_platform_specific_interpolation(tmp_path, monkeypatch):
    demo = trajectory()
    args = dict(config={"timeout": 1}, demos=[demo], iterations=2)
    start = train("bc", tmp_path, **args, callback=lambda _: False)
    assert read(tmp_path / start["checkpoint"])["bc_input_schema"] == 2
    # Even an edit too small to influence the control output must be rejected.
    changed = deepcopy(demo)
    changed[1]["action"][0] = math.nextafter(changed[1]["action"][0], 1.0)
    with pytest.raises(ValueError, match="inputs"):
        train("bc", tmp_path, **{**args, "demos": [changed]}, resume=True)

    def rounded(*args, **kwargs):
        targets, duration = encode_demos(*args, **kwargs)
        return np.nextafter(targets, 0), duration

    monkeypatch.setattr(trainer, "encode_demos", rounded)
    finish = train("bc", tmp_path, **args, resume=True)
    assert finish["iteration"] == 2
    assert load_policy(tmp_path).training_id == load_policy(tmp_path / start["checkpoint"]).training_id


def test_bc_legacy_checkpoints_keep_the_original_fingerprint(tmp_path, monkeypatch):
    demo = trajectory()
    args = dict(config={"timeout": 1}, demos=[demo], iterations=2)

    def legacy(demos, timeout, latest):
        targets, duration = encode_demos(demos, timeout)
        return targets, duration, targets

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_bc_inputs", legacy)
        start = train("bc", tmp_path, **args, callback=lambda _: False)
    assert "bc_input_schema" not in read(tmp_path / start["checkpoint"])
    finish = train("bc", tmp_path, **args, resume=True)
    assert finish["iteration"] == 2
    assert load_policy(tmp_path).training_id == load_policy(tmp_path / start["checkpoint"]).training_id
