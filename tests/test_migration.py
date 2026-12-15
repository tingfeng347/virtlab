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


def test_archive_budget_allows_full_training_history_and_includes_manifest(tmp_path, monkeypatch):
    from virtlab import bundle_limits

    # Up to one checkpoint per iteration plus policy, initial and manifest.
    bundle_limits.check(100_003, 300_000_000)
    work = Project.create(tmp_path / "source")
    path = archive.export(work, tmp_path / "experiment.vlab")
    original = path.read_bytes()
    with ZipFile(path) as z:
        size = z.getinfo("manifest.json").file_size
        assert size == sum(m.file_size for m in z.infolist())
    destination = tmp_path / "导入"
    destination.mkdir()
    for limit, value in (("MAX_ENTRIES", 0), ("MAX_BYTES", size - 1)):
        with monkeypatch.context() as patch:
            patch.setattr(bundle_limits, limit, value)
            with pytest.raises(ValueError, match="Bundle exceeds"):
                archive.export(work, path)
            with pytest.raises(ValueError, match="Bundle exceeds"):
                archive.unpack(path, destination)
            assert path.read_bytes() == original
            assert not list(destination.iterdir())
    monkeypatch.setattr(bundle_limits, "MAX_BYTES", size)
    assert archive.unpack(path, destination).state() == work.state()


def test_selected_empty_folder_is_retained_on_windows(tmp_path, monkeypatch):
    from pathlib import Path

    work = Project.create(tmp_path / "source")
    run = Episode(work).finish()
    path = archive.export(work, tmp_path / "work.vlab", run=run)
    destination = tmp_path / "空 目录"
    destination.mkdir()
    before = destination.stat()
    monkeypatch.setattr(archive, "_WINDOWS", True)
    rename = Path.rename

    def no_directory_replacement(src, dst):
        if dst.exists():
            raise FileExistsError(dst)
        return rename(src, dst)

    monkeypatch.setattr(Path, "rename", no_directory_replacement)
    restored = archive.unpack(path, destination)
    assert destination.stat().st_ino == before.st_ino
    assert restored.run(run) == work.run(run)
    with pytest.raises(FileExistsError):
        archive.unpack(path, destination)
    assert restored.run(run) == work.run(run)


def test_windows_publication_rolls_back_when_the_database_is_locked(tmp_path, monkeypatch):
    from pathlib import Path

    staged, selected = tmp_path / "staged", tmp_path / "selected"
    selected.mkdir()
    (staged / "jobs").mkdir(parents=True)
    (staged / "jobs" / "sample").write_text("checkpoint")
    database = staged / "project.virtlab"
    database.write_text("database")
    rename = Path.rename

    def deny_database(src, dst):
        if src == database:
            assert (selected / "jobs" / "sample").read_text() == "checkpoint"
            raise PermissionError(dst)
        return rename(src, dst)

    monkeypatch.setattr(Path, "rename", deny_database)
    monkeypatch.setattr(archive, "_WINDOWS", True)
    with pytest.raises(PermissionError):
        archive._publish(staged, selected)
    assert not list(selected.iterdir())
    assert (staged / "jobs" / "sample").read_text() == "checkpoint"
    assert database.read_text() == "database"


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
