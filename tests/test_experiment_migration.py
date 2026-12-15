"""Portable training evidence across fresh project directories."""

import json
from zipfile import ZipFile

import mujoco
import pytest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from virtlab import archive, jobs
from virtlab.access import Access, Preferences
from virtlab.desktop.window import Workbench
from virtlab.learning import SkillLibrary
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.runs import Episode, evaluate
from virtlab.storage import encode

pytestmark = pytest.mark.integration


def test_qt_branch_restores_evaluation_model_job_and_reviewed_labels(qtbot, tmp_path, monkeypatch):
    original = Project.create(tmp_path / "原工作台")
    Access(original).robot(builtin("panda"), save=True)
    demo = Episode(original, kind="demo", seed=13).finish()
    segments = [{"start": 2.5, "end": 3.5, "label": "成功夹紧"}]
    original.annotate(demo, note="训练时的示范", selected=True, segments=segments)
    job = jobs.submit(original, "bc", seed=113, iterations=6, detached=False)
    original.annotate(demo, note="之后复核通过", selected=False)
    other = Episode(original, kind="demo").finish()
    original.annotate(other, note="其他项目的私有标注")
    independent = jobs.evaluate(original, job, [31415], iteration=5)[0]["id"]
    before = jobs.evaluate(original, job, [31415], initial=True)[0]["id"]
    branch = Episode.branch(original, independent, 4.2, offset=(0, 0.01)).finish()
    legacy = Episode.branch(original, branch, 4.6)
    legacy.definition.pop("source")
    selected = legacy.finish()
    lib = SkillLibrary(original.root / "skills")
    version = lib.publish("抓放入盒", jobs.folder(original, job) / "policy.json")

    host = Workbench(original, {"confirm_exit": False}, Preferences(tmp_path / "prefs"))
    qtbot.addWidget(host)
    host.show()
    messages = []
    monkeypatch.setattr(host, "message", messages.append)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)

    def roundtrip(name, key=None):
        path = tmp_path / (name + ".vlab")
        folder = tmp_path / name
        folder.mkdir()

        def choose(*args):
            assert key in args[3]
            return key, True

        monkeypatch.setattr(QInputDialog, "getItem", choose)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(folder))
        host.pack(full=bool(key))
        with ZipFile(path) as z:
            assert "其他项目的私有标注" not in z.read("manifest.json").decode()
        host.unpack()
        assert host.project.root == folder and "已验证" in messages[-1]
        assert not archive.capabilities(host.project)["missing"]
        return host.project

    clone = roundtrip("二层分支", selected)
    assert host.mode == "experiments"
    assert host.page.original["id"] == branch and host.page.branch["id"] == selected
    host.seek(4.6)
    assert host.ui["experiments_time"] == 4.6
    assert {r["id"] for r in clone.runs()} == {independent, branch, selected, demo}
    for rid in (independent, branch, selected, demo):
        assert clone.run(rid) == original.run(rid)
    assert jobs.metrics(clone, job) == jobs.metrics(original, job)
    assert jobs.get_job(clone, job) == jobs.get_job(original, job)
    reviewed = jobs.get_job(clone, job)["definition"]["demos"][0]["labels"]
    assert reviewed["selected"] and reviewed["note"] == "训练时的示范"
    assert not clone.run(demo)["labels"]["selected"]
    reports = {r["id"]: r for r in archive.capabilities(clone)["runs"]}
    for rid in (independent, branch, selected):
        assert reports[rid]["training_job"] == job and reports[rid]["training_available"]
        assert reports[rid]["playback"] and reports[rid]["branch"]
    host.switch("datasets")
    assert host.page.strip.segments == segments
    assert "之后复核通过" in host.page.logs.toPlainText()
    host.switch("training")
    assert host.page.history == jobs.metrics(original, job)
    logs = " ".join(s for _, s in host.page._evaluation_logs())
    assert independent in logs and before not in logs
    assert "第 5 轮" in logs and "31415" in logs
    replay = jobs.evaluate(clone, job, [31415], iteration=5)[0]["id"]
    actual, expected = clone.run(replay), original.run(independent)
    assert actual["definition"] == expected["definition"]
    assert actual["frames"] == expected["frames"]
    assert actual["result"] == expected["result"]

    host.set_project(original)
    task_copy = roundtrip("训练任务", job)
    assert host.mode == "training" and host.page.task["id"] == job
    assert {r["id"] for r in task_copy.runs()} == {independent, before, demo}
    logs = " ".join(s for _, s in host.page._evaluation_logs())
    assert independent in logs and before in logs and "训练前" in logs
    host.set_project(original)
    lite = roundtrip("只带技能")
    assert not lite.runs() and not jobs.jobs(lite)
    skill = SkillLibrary(lite.root / "skills").resolve("抓放入盒")
    assert skill.sha256 == version
    lite.edit({"bin": {"position": [0.505, -0.18, 0.05]}})
    debug = Episode(lite, policy=skill.as_dict()).finish()
    assert lite.run(debug)["result"]["success"]
    (report,) = archive.capabilities(lite)["runs"]
    assert report["playback"] and report["branch"] and not report["training_available"]
    assert report["training_job"] is None
    assert host.close()


def test_linking_requires_an_exact_unique_policy_and_environment(tmp_path):
    p = Project.create(tmp_path / "work")
    p.configure(protocol={"timeout": 1.0})
    options = dict(iterations=1, seed=12, options={"batch_size": 2}, detached=False)
    first = jobs.submit(p, "ppo", **options)
    metric = jobs.metrics(p, first)[0]
    policy = jobs.verified_policy(p, first, metric)
    debug = Episode(p, policy=policy.as_dict()).finish()
    official = jobs.evaluate(p, first, [101])[0]["id"]
    copy = archive.unpack(archive.export(p, tmp_path / "one", run=debug), tmp_path / "single")
    assert [j["id"] for j in jobs.jobs(copy)] == [first]
    assert [r["id"] for r in copy.runs()] == [debug]
    assert copy.get("layout") == {"mode": "debug", "debug": debug, "debug_time": 0}
    scenes = [p.state(), p.state(), p.state()]
    scenes[0]["scene"]["bin"]["position"][0] += 0.005
    scenes[1]["protocol"]["stable_time"] = 0.7
    scenes[2]["simulation"]["frequency"] = 25
    mismatch = [Episode(p, policy=policy.as_dict(), state=state).finish() for state in scenes]
    source = {"job": first, "iteration": 0}
    mismatched_source = evaluate(p, policy.as_dict(), [7], source=source)[0]["id"]
    reports = {r["id"]: r for r in archive.capabilities(p)["runs"]}
    assert all(not reports[r]["training_available"] for r in [*mismatch, mismatched_source])

    second = jobs.submit(p, "ppo", **options)
    assert jobs.metrics(p, second)[0]["policy_sha256"] == policy.sha256
    # Removing an optional checkpoint must not turn two matching tasks into
    # one unique origin, or lose the formal evaluation in its own job export.
    (jobs.folder(p, first) / metric["checkpoint"]).unlink()
    jobs.evaluate(p, second, [505])
    ambiguous = archive.unpack(archive.export(p, tmp_path / "two", run=debug), tmp_path / "ambiguous")
    assert not jobs.jobs(ambiguous)
    assert not archive.capabilities(ambiguous)["runs"][0]["training_available"]
    task = archive.unpack(archive.export(p, tmp_path / "task", job=first), tmp_path / "task-copy")
    assert [r["id"] for r in task.runs()] == [official]
    assert [t["id"] for t in jobs.jobs(task)] == [first]
    assert archive.capabilities(task)["runs"][0]["training_job"] == first


def test_reject_missing_parent_or_training_input_and_report_unavailable_resume(tmp_path, monkeypatch):
    p = Project.create(tmp_path / "lab")
    demo = Episode(p, kind="demo").finish()
    p.annotate(demo, selected=True)
    job = jobs.submit(p, "bc", iterations=2, detached=False)
    parent = jobs.evaluate(p, job, [7])[0]["id"]
    branch = Episode.branch(p, parent, 3.8).finish()
    with ZipFile(archive.export(p, tmp_path / "full", run=branch)) as z:
        manifest = json.loads(z.read("manifest.json"))
        files = {name: z.read(name) for name in manifest["files"]}
    for missing in (parent, demo):
        path = tmp_path / missing
        data = {**manifest, "runs": [r for r in manifest["runs"] if r["id"] != missing]}
        with ZipFile(path, "w") as z:
            z.writestr("manifest.json", encode(data))
            for name, content in files.items():
                z.writestr(name, content)
        destination = tmp_path / "copy"
        with pytest.raises(ValueError, match=missing):
            archive.unpack(path, destination)
        assert not destination.exists()

    with p.connect(write=True) as db:
        jobs._update(db, job, status="interrupted")
    assert archive.capabilities(p)["resume"] == [job]
    with monkeypatch.context() as patch:
        patch.setattr(mujoco, "__version__", "different")
        assert not archive.capabilities(p)["resume"]
    (jobs.folder(p, job) / jobs.metrics(p, job)[-1]["checkpoint"]).unlink()
    assert not archive.capabilities(p)["resume"]


def test_legacy_unlinked_branch_is_replayable_without_a_layout(tmp_path):
    project = Project.create(tmp_path / "before")
    project.configure(protocol={"timeout": 1.0})
    job = jobs.submit(project, "ppo", iterations=1, options={"batch_size": 2}, detached=False)
    parent = jobs.evaluate(project, job, [3])[0]["id"]
    child = Episode.branch(project, parent, 0)
    child.definition.pop("source")
    branch = child.finish()
    # Early exports retained the parent and branch but omitted the job.
    with ZipFile(archive.export(project, tmp_path / "current", run=branch)) as full:
        manifest = json.loads(full.read("manifest.json"))
    manifest.pop("focus")
    manifest.update(jobs=[], files={})
    with ZipFile(tmp_path / "legacy", "w") as z:
        z.writestr("manifest.json", encode(manifest))
    restored = archive.unpack(tmp_path / "legacy", tmp_path / "restored")
    assert not restored.get("layout")
    assert restored.run(branch) == project.run(branch)
    for row in archive.capabilities(restored)["runs"]:
        assert row["playback"] and row["branch"]
        assert not row["training_available"] and row["training_job"] is None
