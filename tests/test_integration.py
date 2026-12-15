import json
from pathlib import Path
import time
from zipfile import ZipFile

import pytest
import numpy as np

from virtlab import archive, jobs
from virtlab.project import Project, Conflict
from virtlab.runs import Episode, observe, record_robot, evaluate
from virtlab.agent import Tools, propose
from virtlab.access import Access
from virtlab.robots import builtin
from virtlab.sensors import read_dataset, export_dataset

pytestmark = pytest.mark.integration


@pytest.fixture
def p(tmp_path):
    return Project.create(tmp_path / "vl")


def test_compare(p, tmp_path):
    r = Episode(p, interval=0.2, place_offset=(0, 0.09)).finish()
    old = p.run(r)
    assert old["result"]["reason"] == "rim_collision"
    assert old["frames"][210]["cube"][2] > 0.1
    p.edit({"bin": {"position": [0.51, -0.16, 0.05]}})
    replay = Episode.branch(p, r, 3.80).finish()
    assert old["frames"] == p.run(replay)["frames"]
    b = Episode.branch(p, r, 3.80, offset=(0, -0.04)).finish()
    assert p.run(b)["result"]["success"]
    assert p.run(r) == old
    p.put("token", "very-private")
    package = archive.export(p, tmp_path / "full.vlab", run=b)
    with ZipFile(package) as f:
        assert b"very-private" not in f.read("manifest.json")
    clone = archive.unpack(package, tmp_path / "clone")
    assert clone.run(r) == old and clone.run(b) == p.run(b)
    assert clone.state() == p.state()
    assert not archive.unpack(archive.export(p, tmp_path / "lite.vlab"), tmp_path / "lite").runs()
    replay2 = Episode.branch(clone, b, 3.8).finish()
    assert clone.run(replay2)["frames"] == p.run(b)["frames"]


def test_role_boundary_and_annotation(p, tmp_path):
    e = Episode(p, kind="evaluation")
    with pytest.raises(PermissionError):
        e.step([0, 0, 0, 0])
    with pytest.raises(PermissionError):
        observe(e.world, p.state()["protocol"], ["cube"])
    rid = e.finish()
    robot = Tools(p, "robot", writes=True)
    with pytest.raises(PermissionError):
        robot.call("observe", dict(run=rid, index=0, keys=["cube"]))
    assert robot.call("observe", dict(run=rid, index=0, keys=["time"])) == {"time": 0}
    with pytest.raises(PermissionError):
        robot.call("scene", {})
    agent = Tools(p, "modeler", writes=True)
    plan = propose(p, "scene", "把盒子加宽 4 厘米，位置别动。")
    assert plan["args"]["changes"]["bin"]["size"][0] == 0.28
    agent.call("apply", plan["args"])
    with pytest.raises(Conflict):
        agent.call("apply", plan["args"])
    with pytest.raises(PermissionError):
        export_dataset(p, [rid], tmp_path / "leak.zip")
    with pytest.raises(PermissionError):
        Tools(p, "researcher", writes=True).call("train", {"algorithm": "ppo", "iterations": 10})


def test_multimodal_export(p, tmp_path):
    rid = Episode(p, kind="demo").finish()
    path = tmp_path / "dataset.zip"
    p.annotate(rid, note="ok", selected=True)
    export_dataset(p, [rid], path, image_stride=210, width=256, height=160)
    ep = read_dataset(path)["episodes"][0]
    assert ep["labels"]["note"] == "ok"
    assert ep["frames"] == p.run(rid)["frames"]
    sample = ep["samples"][1]
    assert sample["time"] == pytest.approx(4.2)
    with ZipFile(path) as z:
        for k, dtype in (("segmentation", np.int32), ("depth", np.float32)):
            with z.open(sample[k]) as f:
                array = np.load(f, allow_pickle=False)
                assert array.dtype == dtype and np.ptp(array) > 0


def wait(p, jid, accepted, timeout=90):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        item = jobs.get_job(p, jid)
        if item["status"] in accepted:
            return item
        assert item["status"] != "failed", item["error"]
        time.sleep(0.05)
    raise TimeoutError(jid)


def test_independent_worker(p, tmp_path):
    demo = Episode(p, kind="demo").finish()
    p.annotate(demo, selected=True)
    job = jobs.submit(p, "bc", iterations=5)
    jobs.request(p, job, "pause")
    task = wait(Project(p.root), job, {"paused"})
    assert 0 < task["progress"]["iteration"] < 5
    copy = archive.unpack(archive.export(p, tmp_path / "bc.vlab", job=job), tmp_path / "restored")
    for obj in (copy, p):
        jobs.request(obj, job, "resume")
        wait(obj, job, {"completed"})
    policy = jobs.folder(p, job) / "policy.json"
    assert policy.read_bytes() == (jobs.folder(copy, job) / "policy.json").read_bytes()
    assert len(jobs.metrics(p, job)) == 5
    assert evaluate(p, policy, [105])[0]["success"]


@pytest.mark.parametrize("model", ["go2", "panda", "mjx_panda"])
def test_robot_import(p, tmp_path, model):
    access = Access(p)
    report = access.robot(builtin(model), save=True)
    assert report["verified"]
    assert p.run(record_robot(p, seconds=0.2))["frames"][-1]["time"] == pytest.approx(0.2)
    if model != "go2":
        assert p.run(Episode(p).finish())["result"]["success"]
    access.grants["mjcf"]["files"] = "none"
    with pytest.raises(PermissionError):
        access.robot(builtin(model))
    lite = archive.unpack(archive.export(p, tmp_path / "demo.vlab"), tmp_path / "clone")
    assert archive.capabilities(lite)["missing"]
