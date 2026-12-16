"""Branch depth and referential integrity for native archive indexing."""

import json
from zipfile import ZipFile

import pytest

from virtlab import archive
from virtlab._experiments import branch_checkpoint
from virtlab.project import Project
from virtlab.runs import Episode
from virtlab.storage import encode, run_digest


def test_archive_only_offers_a_branch_if_a_checkpoint_can_continue(tmp_path):
    project = Project.create(tmp_path / "lab")
    project.configure(protocol={"timeout": 0.1, "stable_time": 0.05})
    end = Episode(project, interval=0)
    while not end.done:
        end.step()
    end.checkpoint()
    final = end.save()
    with pytest.raises(ValueError, match="earlier"):
        Episode.branch(project, final, 0.1, manual=True)

    # The last frame of a short manual demo cannot replay further, but it
    # can still become the first frame under live control.
    demo = Episode(project, kind="demo", action_source="manual", interval=0)
    action = [0.46, -0.20, 0.25, 0.045]
    demo.step(action)
    demo.checkpoint()
    short = demo.save()
    with pytest.raises(ValueError, match="earlier"):
        Episode.branch(project, short, 0.02)
    Episode.branch(project, short, 0.02, manual=True).step(action)
    reports = archive.capabilities(project)["runs"]
    assert {r["id"]: r["branch"] for r in reports} == {final: False, short: True}


def test_archive_uses_the_drivers_cursor_and_checkpoint_clock(tmp_path):
    project = Project.create(tmp_path / "lab")
    episode = Episode(project, interval=0)
    episode.step()
    i = episode.checkpoint()
    assert branch_checkpoint(vars(episode), 0.01) is None
    assert branch_checkpoint(vars(episode), 0.0199999) == episode.frames[i]["time"]
    episode.checkpoints[str(i)]["time"] = 0.01
    bad = episode.save()
    with pytest.raises(ValueError, match="保存点"):
        Episode.branch(project, bad, 0.02, manual=True)
    report = archive.capabilities(project)["runs"][0]
    assert report["playback"] and not report["branch"]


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
