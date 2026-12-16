"""Branch depth and referential integrity for native archive indexing."""

import json
from zipfile import ZipFile

import pytest

from virtlab import archive
from virtlab.project import Project
from virtlab.storage import encode, run_digest


def test_deep_lineage_roundtrips_parent_first_without_recursion(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "source")
    # Model a long series of tiny snapshots without starting 1,200 simulations.
    records = {}
    trace = {"frames": [{"time": 0.0}], "checkpoints": {}}
    rid = None
    for i in range(1200):
        definition = {"state": {"robot": None}}
        if rid is not None:
            definition.update(parent=rid, parent_sha256=records[rid]["digest"])
        rid = f"BR_{i:04}" if i else "RUN_001"
        kind = "branch" if i else "debug"
        records[rid] = dict(
            id=rid,
            created="2026-12-16",
            kind=kind,
            result={},
            definition=definition,
            digest=run_digest(kind, definition, {}, encode(trace)),
            **trace,
        )
    monkeypatch.setattr(project, "run", records.__getitem__)
    path = archive.export(project, tmp_path / "long.vlab", run=rid)
    restored = archive.unpack(path, tmp_path / "restored")
    assert [row["id"] for row in restored.runs()] == list(records)
    assert restored.get("layout") == {"mode": "experiments", "original": "BR_1198", "branch": rid}


def test_ambiguous_archive_is_rejected_before_publishing(tmp_path):
    project = Project.create(tmp_path / "source")
    run = project.record("debug", {"state": project.state()}, {}, [{"time": 0.0}], {})
    with ZipFile(archive.export(project, tmp_path / "valid.vlab", run=run)) as bundle:
        data = json.loads(bundle.read("manifest.json"))
    data["runs"] *= 2
    path = tmp_path / "duplicate.vlab"
    with ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", encode(data))
    with pytest.raises(ValueError, match="duplicate recording"):
        archive.unpack(path, tmp_path / "target")
    assert not (tmp_path / "target").exists()
