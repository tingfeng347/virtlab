"""Exercise the same project and model on a second local path."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from virtlab import archive
from virtlab.access import Access
from virtlab.dependencies import MissingModel, model_source, restore_builtin
from virtlab.learning import Policy, SkillLibrary
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.runs import Episode, record_robot
from virtlab.storage import encode, run_digest


def test_lineage_model_closure_and_relink(tmp_path):
    work = Project.create(tmp_path / "p")
    arm = Episode(work, interval=1).finish()
    access = Access(work)
    access.robot(builtin("go2_menagerie"), save=True)
    robot = work.state()["robot"]
    path = model_source(work, robot).path
    (path.parent / "unreferenced.xml").write_text("must stay local")
    run = record_robot(work, 0.2)
    # A later selection must not hide the model dependency of a historical run.
    work.set_robot()
    no_files = archive.unpack(archive.export(work, tmp_path / "lite", run=run), tmp_path / "copy")
    caps = archive.capabilities(no_files)
    assert caps["active_model"] and not caps["playback"] and caps["missing"]
    assert restore_builtin(no_files, robot, Access(no_files))
    assert archive.capabilities(no_files)["playback"]
    assert model_source(no_files, robot).digest == robot["digest"]
    licenses = {p: p.read_bytes() for p in path.parent.glob("LICENSE*")}
    full = archive.export(work, tmp_path / "full", run=run, include_assets=True)
    assert full == tmp_path / "full" and full.is_file()
    assert licenses and all(p.read_bytes() == content for p, content in licenses.items())
    with ZipFile(full) as z:
        names = z.namelist()
        assert not any(n.endswith("unreferenced.xml") for n in names)
        assert any(n.endswith("LICENSE.menagerie") for n in names)
    copy = archive.unpack(full, tmp_path / "restored")
    assert copy.run(run) == work.run(run)
    assert not archive.capabilities(copy)["missing"]
    model_source(copy, robot).path.write_text("<mujoco/>")
    with pytest.raises(MissingModel):
        model_source(copy, robot)
    arm_only = archive.unpack(archive.export(work, tmp_path / "arm", run=arm), tmp_path / "arm-only")
    assert archive.capabilities(arm_only)["runs"][0]["branch"]


def test_skill_versions_and_canonical_hashes(tmp_path):
    work = Project.create(tmp_path / "p")
    library = SkillLibrary(work.root / "skills")
    old = library.publish("抓放", Policy("ppo", np.zeros(2)))
    active = library.publish("抓放", Policy("ppo", np.ones(2)))
    run = Episode(work).finish()
    item = work.run(run)
    assert item["digest"] == run_digest(
        item["kind"],
        item["definition"],
        item["result"],
        encode({k: item[k] for k in ("frames", "checkpoints")}),
    )
    clone = archive.unpack(archive.export(work, tmp_path / "proj"), tmp_path / "copy")
    recovered = SkillLibrary(clone.root / "skills")
    assert recovered.resolve("抓放").sha256 == active
    assert recovered.resolve("抓放", old).sha256 == old
    assert not clone.runs()


def test_bad_bundle_never_attaches_partial_database(tmp_path):
    p = Project.create(tmp_path / "p")
    run = Episode(p).finish()
    with ZipFile(archive.export(p, tmp_path / "full", run=run)) as z:
        data = json.loads(z.read("manifest.json"))
    data["runs"][0]["frames"][0]["time"] = 0.01
    with ZipFile(tmp_path / "changed", "w") as z:
        z.writestr("manifest.json", encode(data))
    with pytest.raises(ValueError, match="checksum"):
        archive.unpack(tmp_path / "changed", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "secret", ["Bearer abcdefghij", "sk-this_is_a_fake_demo_token", "api_key=private"]
)
def test_dataset_and_archive_keep_existing_files_on_rejection(tmp_path, secret):
    from virtlab.sensors import export_dataset

    p = Project.create(tmp_path / "lab")
    rid = Episode(p, kind="demo").finish()
    p.annotate(rid, note=secret)
    dest = tmp_path / "output.zip"
    dest.write_bytes(b"previous")
    with pytest.raises(ValueError, match="密钥"):
        export_dataset(p, [rid], dest)
    with pytest.raises(ValueError, match="密钥"):
        archive.export(p, dest, run=rid)
    assert dest.read_bytes() == b"previous"


def test_export_never_overwrites_live_project_data(tmp_path):
    from virtlab.sensors import export_dataset

    p = Project.create(tmp_path / "lab")
    rid = Episode(p, kind="demo").finish()
    for dest in (
        p.db,
        p.root / "project.virtlab-wal",
        p.root / "jobs/BC_001/policy.json",
        p.root / "assets/robot.xml",
        p.root / "backups/copy.virtlab",
    ):
        with pytest.raises(ValueError, match="导出位置"):
            archive.export(p, dest)
        with pytest.raises(ValueError, match="导出位置"):
            export_dataset(p, [rid], dest)
    assert p.run(rid)["result"]["success"]
