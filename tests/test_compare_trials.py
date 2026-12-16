"""Byte comparison must detect training drift even when task scores stay unchanged."""

import hashlib
import json

import pytest

from scripts.compare_trials import compare


def _trial(root, seed):
    root.mkdir(exist_ok=True)
    data = json.dumps(
        dict(runtime=root.name, build_sha256={}, files_sha256={}, training_seeds=[seed])
    ).encode()
    (root / "inputs.json").write_bytes(data)
    report = dict(
        inputs_sha256=hashlib.sha256(data).hexdigest(),
        results={"expert": {"successes": 1, "total": 1}},
    )
    (root / "summary.json").write_text(json.dumps(report))
    for name in (
        "1.json.gz",
        "sources.json",
        "initial.json",
        "policy.json",
        "step_000001.json",
        "metrics.json",
        "evaluation.json",
    ):
        (root / name).write_bytes(b"{}")


def test_compare_distinguishes_host_changes_from_training_drift(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _trial(old, 7)
    _trial(new, 7)
    assert compare(old, new)["comparison"]["trajectories"]["identical"] == 1
    with pytest.raises(ValueError, match="distinct"):
        compare(old, old)
    (new / "metrics.json").write_bytes(b"{ }")
    with pytest.raises(ValueError, match="Different metrics file"):
        compare(old, new)
    (new / "metrics.json").unlink()
    with pytest.raises(ValueError, match="Unmatched metrics file"):
        compare(old, new)
    _trial(new, 42)
    with pytest.raises(ValueError, match="seeds"):
        compare(old, new)
    (new / "inputs.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="inputs changed"):
        compare(old, new)
