"""Keep project and externally fine-tuned policies separate, including through the CLI."""

import sys

import pytest

from virtlab import jobs
from virtlab.__main__ import execute, parser
from virtlab.learning import load_policy
from virtlab.project import Project


def test_cli_without_optional_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "virtlab.pytorch", None)
    with pytest.raises(RuntimeError, match="PyTorch runtime required"):
        execute(parser().parse_args(["torch-import", "sample.pt", "out.json"]))


@pytest.mark.integration
def test_torch_exchange_and_formal_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from virtlab.pytorch import load_weights

    monkeypatch.setenv("HOME", str(tmp_path))
    project = Project.create(tmp_path / "project")
    project.configure(protocol={"timeout": 1.0})
    config = {"batch_size": 2, "device": "torch:cpu"}
    job = jobs.submit(project, "ppo", iterations=2, options=config, detached=False)
    assert jobs.get_job(project, job)["progress"]["device"] == "torch:cpu"
    cli = parser()

    def run(*args):
        return execute(cli.parse_args(["-p", str(project.root), *map(str, args)]))

    for count, args in enumerate([["--initial"], ["--iteration", "1"], []]):
        out = tmp_path / f"第{count}轮.pt"
        exported = run("torch-export", job, out, *args)
        policy = load_weights(out)
        assert exported["iteration"] == policy.iteration == count
        assert exported["policy_sha256"] == policy.sha256
        converted = tmp_path / f"第{count}轮.json"
        assert execute(cli.parse_args(["torch-import", str(out), str(converted)]))["iteration"] == count
        assert load_policy(converted).sha256 == policy.sha256
    with pytest.raises(ValueError, match="already exists"):
        run("torch-export", job, out)
    with pytest.raises(ValueError, match="already exists"):
        run("torch-import", out, converted)
    with pytest.raises(ValueError, match="separate export path"):
        run("torch-export", job, jobs.folder(project, job) / "other.pt")
    with pytest.raises(ValueError, match="Unknown iteration"):
        run("torch-export", job, tmp_path / "bad.pt", "--iteration", 3)
    result = run("torch-evaluate", out, "--seeds", 203)[0]
    record = project.run(result["id"])
    assert record["kind"] == "evaluation"
    assert record["definition"]["source"] == dict(
        format="virtlab.pt", iteration=2, policy_sha256=policy.sha256
    )
    expected = jobs.evaluate(project, job, [203])[0]
    assert {**result, "id": expected["id"]} == expected
    (jobs.folder(project, job) / "policy.json").write_bytes(
        (jobs.folder(project, job) / "initial.json").read_bytes()
    )
    with pytest.raises(ValueError, match="checksum"):
        run("torch-export", job, tmp_path / "changed.pt")
    assert not (tmp_path / "changed.pt").exists()
