import time
from zipfile import ZipFile

import numpy as np
import pytest

from virtlab import archive, jobs
from virtlab.access import Access
from virtlab.agent import Tools, propose
from virtlab.project import Conflict, Project
from virtlab.robots import builtin
from virtlab.runs import Episode, evaluate, observe, record_robot
from virtlab.sensors import export_dataset, read_dataset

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
                if k == "segmentation":
                    labels = ep["segmentation_labels"]
                    pairs = np.unique(array.reshape(-1, 2), axis=0)
                    visible = set()
                    for obj, kind in pairs:
                        if obj == -1:
                            assert kind == -1
                            continue
                        assert labels[obj]["object_type"] == kind
                        assert labels[obj]["object_id"] == obj
                        visible.add(labels[obj]["body"])
                    assert {"bin", "table", "cube"}.issubset(visible)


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


def test_agent_uses_selected_outcome_and_proposes_real_checkpoint(p):
    first = Episode(p, interval=0.2, place_offset=(0, -0.094)).finish()
    draft = propose(p, "debug", "为什么方块碰到了盒沿？", {"run": first, "time": 4.2})
    assert draft["args"]["time"] == pytest.approx(3.8)
    assert "cm" in draft["zh"] and "碰沿" in draft["zh"]
    other = Episode.branch(p, first, 3.8, offset=(0, 0.04)).finish()
    diff = propose(p, "experiments", "这两次有什么不同？", {"run": other, "original": first})
    assert "4 cm" in diff["zh"] and diff["args"]["time"] == pytest.approx(3.8)
    explanation = propose(p, "debug", "为什么碰沿？", {"run": other, "time": 4.2})
    assert "稳定" in explanation["zh"] and "碰沿" not in explanation["zh"]
    broken = p.state()["scene"]
    broken["cube"].update(mass=None, inertia=None)
    fix = Tools(p, "modeler").call("repair", {"scene": broken})
    assert fix["estimates"]["cube"]["mass"] > 0 and not fix["errors"]


def test_nonintegral_control_period_replay(p):
    p.configure(simulation={"frequency": 60})
    first = Episode(p, interval=0.2).finish()
    recording = p.run(first)
    assert recording["frames"][60]["time"] == pytest.approx(1)
    assert len(recording["frames"]) == 601
    assert recording["frames"] == p.run(Episode.branch(p, first, 3.8).finish())["frames"]
    with pytest.raises(ValueError):
        p.configure(simulation={"frequency": 500, "timestep": 0.01})


def test_formal_cli_evaluation_pins_approved_versions_and_seeds(p):
    from virtlab.__main__ import execute, parser

    p.configure(protocol={"timeout": 1.0})
    job = jobs.submit(p, "ppo", iterations=2, options={"batch_size": 2}, detached=False)
    folder = jobs.folder(p, job)
    history = jobs.metrics(p, job)

    def evaluation(*args):
        return execute(parser().parse_args(["-p", str(p.root), "evaluate", job, *args]))

    for args, iteration in [(("--initial",), 0), (("--iteration", "1"), 1), ((), 2)]:
        trial = evaluation(*args, "--seeds", "20001")[0]
        source = p.run(trial["id"])["definition"]["source"]
        assert source["iteration"] == iteration
        key = "policy_sha256" if iteration else "initial_sha256"
        assert source["policy_sha256"] == history[max(0, iteration - 1)][key]
    for args in [("--seeds", "1", "-2"), ("--seeds", "2", "2"), ("--iteration", "3")]:
        with pytest.raises(ValueError):
            evaluation(*args)
    initial = folder / "initial.json"
    final = folder / "policy.json"
    initial.write_bytes(final.read_bytes())
    with pytest.raises(ValueError, match="校验"):
        evaluation("--initial")
    final.write_bytes((folder / history[0]["checkpoint"]).read_bytes())
    with pytest.raises(ValueError, match="校验"):
        evaluation()
    assert len(p.runs()) == 3
