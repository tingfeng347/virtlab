"""Isolated CLI round trips. The transport double never starts or connects to Docker."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import remote
from virtlab import archive, jobs
from virtlab.project import Project
from virtlab.runs import Episode

TARGET = ["--context", "gpu-test", "--container", "virtlab-one"]
IDENTITY = "abcd" * 16
INFO = f"{IDENTITY}|/virtlab-one|1|true|none|ok"


def invoke(*args):
    return remote.main([*TARGET, *map(str, args)])


@pytest.fixture(autouse=True)
def transport(monkeypatch, tmp_path):
    state = SimpleNamespace(calls=[], info=INFO, execute=False, corrupt_upload=False)
    home = tmp_path / "isolated"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(remote, "PROJECT", str(tmp_path / "remote project"))

    def run(argv, **kwargs):
        assert argv[:3] == ["docker", "--context", "gpu-test"]
        assert kwargs["check"] and not kwargs.get("shell")
        args = argv[3:]
        state.calls.append(args)
        if args[0] == "container":
            assert args == ["container", "inspect", "--format", remote.INSPECT, "virtlab-one"]
            return SimpleNamespace(stdout=(state.info + "\n").encode())
        if args[0] == "run":
            return
        assert args[0] == "exec"
        cmd = args[2:] if args[1] == "-i" else args[1:]
        assert cmd[:2] == [IDENTITY, "python"]
        if state.execute:
            assert cmd[2:4] in (["-m", "virtlab"], ["-c", remote.TRANSFER])
            if state.corrupt_upload and cmd[4] == "upload":
                cmd[-1] = "0" * 64
            return subprocess.run([sys.executable, *cmd[2:]], **kwargs)

    monkeypatch.setattr(
        remote,
        "subprocess",
        SimpleNamespace(
            run=run,
            DEVNULL=subprocess.DEVNULL,
            PIPE=subprocess.PIPE,
            CalledProcessError=subprocess.CalledProcessError,
        ),
    )
    return state


def test_explicit_target_and_closed_operation_list(transport):
    for argv in (
        ["hardware"],
        [*TARGET, "exec", "env"],
        ["--context", "gpu-test", "--container", "existing", "status"],
        [*TARGET, "create", "--image=--privileged"],
        [*TARGET, "pause", "../../other"],
        [*TARGET, "download", "--job", "RUN_001", "x.vlab"],
        [*TARGET, "train", "ppo", "--device", "cuda:0; echo"],
        [*TARGET, "run", "--policy", "outside"],
        [*TARGET, "evaluate", "BC_001", "--initial", "--iteration", "1"],
    ):
        with pytest.raises(SystemExit):
            remote.main(argv)
    assert not transport.calls


def test_dedicated_container_with_optional_gpu(transport):
    for args in ([], ["--gpus", "all"]):
        assert invoke("create", "--image", "virtlab:test", *args) == 0
        assert transport.calls[-1] == [
            "run",
            "--detach",
            "--init",
            "--pull=never",
            "--network=none",
            "--label",
            "org.virtlab.remote=1",
            "--name",
            "virtlab-one",
            *args,
            "--entrypoint",
            "sleep",
            "virtlab:test",
            "infinity",
        ]


@pytest.mark.parametrize(
    ("field", "replacement"),
    [(0, "short"), (1, "/other"), (2, ""), (3, "false"), (4, "bridge"), (5, "unsafe")],
)
def test_no_execution_against_wrong_or_unsafe_container(transport, field, replacement):
    fields = INFO.split("|")
    fields[field] = replacement
    transport.info = "|".join(fields)
    assert invoke("stop", "PPO_001") == 1
    assert len(transport.calls) == 1


def test_bound_commands_use_id_and_exact_cli_arguments(transport):
    for args in (
        ["hardware"],
        ["status"],
        ["robot"],
        ["pause", "PPO_002"],
        ["resume", "BC_001"],
        ["stop", "BC_001"],
        ["metrics", "PPO_002"],
        ["evaluate", "PPO_002", "--iteration", "2", "--seeds", "101", "202"],
    ):
        assert invoke(*args) == 0
        scope = [] if args == ["hardware"] else ["-p", remote.PROJECT]
        assert transport.calls[-1] == ["exec", IDENTITY, "python", "-m", "virtlab", *scope, *args]
    assert invoke("train", "ppo", "--device", "cuda:0", "--batch-size", "4") == 0
    train = transport.calls[-1]
    assert train[train.index("--device") + 1] == "cuda:0"
    assert json.loads(train[train.index("--options") + 1]) == {"batch_size": 4}


def test_invalid_uploads_and_existing_downloads_never_connect(tmp_path, transport):
    wrong = tmp_path / "not-a-bundle.vlab"
    wrong.write_bytes(b"private")
    assert invoke("upload", wrong) == 1
    assert invoke("download", wrong, "--run", "RUN_001") == 1
    assert wrong.read_bytes() == b"private"
    with ZipFile(wrong, "w") as bundle:
        bundle.writestr(
            "manifest.json", json.dumps({"format": "virtlab/1", "revisions": [1], "files": {}})
        )
        bundle.writestr("unrelated.txt", "private")
    assert invoke("upload", wrong) == 1
    assert invoke("upload", tmp_path) == 1
    assert not transport.calls


def test_remote_respects_the_same_uncompressed_budget_as_unpack(tmp_path, transport, monkeypatch):
    from virtlab import bundle_limits

    bundle = archive.export(Project.create(tmp_path / "local"), tmp_path / "sample.vlab")
    with ZipFile(bundle) as reader:
        limit = sum(entry.file_size for entry in reader.infolist())
    monkeypatch.setattr(bundle_limits, "MAX_BYTES", limit - 1)
    assert invoke("upload", bundle) == 1
    assert not transport.calls
    with pytest.raises(ValueError, match="Bundle exceeds"):
        archive.unpack(bundle, tmp_path / "restored")


def test_checksum_and_publication_never_replace_a_racing_file(tmp_path):
    args = remote.parser().parse_args([*TARGET, "download", "--job", "PPO_001", "out.vlab"])
    saved = tmp_path / "out.vlab"

    def corrupt(*args, stdout):
        stdout.write(b"partial transfer" * 8)
        stdout.flush()

    with pytest.raises(ValueError, match="checksum"):
        remote.download(corrupt, args, saved)
    assert not saved.exists()

    def racing(*args, stdout):
        saved.write_bytes(b"keep this")
        stdout.write(b"content" + hashlib.sha256(b"content").digest())
        stdout.flush()

    with pytest.raises(FileExistsError):
        remote.download(racing, args, saved)
    assert saved.read_bytes() == b"keep this"


@pytest.mark.integration
def test_real_cli_run_and_local_checkpoint_takeover(tmp_path, transport):
    transport.execute = True
    source = Project.create(tmp_path / "local")
    path = archive.export(source, tmp_path / "输入 项目 ;$.vlab")
    transport.corrupt_upload = True
    assert invoke("upload", path) == 1
    assert not (tmp_path / "remote project").exists()
    transport.corrupt_upload = False
    assert invoke("upload", path) == 0
    assert all(str(path) not in repr(call) for call in transport.calls)
    assert invoke("run", "--interval", ".2", "--place", "0", "-.094") == 0
    project = Project(remote.PROJECT)
    (trial,) = project.runs()
    assert invoke("upload", path) == 1
    assert project.runs() == [trial] and not source.runs()
    result = tmp_path / "取回 记录.vlab"
    assert invoke("download", "--run", trial["id"], result, "--include-assets") == 0
    restored = archive.unpack(result, tmp_path / "restored")
    original = project.run(trial["id"])
    assert restored.run(trial["id"]) == original
    branch = Episode.branch(restored, trial["id"], 3.8, manual=True)
    branch.step(branch.world.expert())
    child = restored.run(branch.save())
    assert child["definition"]["at"] == pytest.approx(3.8)
    assert child["definition"]["modification"]["manual"]
    assert restored.run(trial["id"]) == original and len(project.runs()) == 1


@pytest.mark.integration
def test_detached_cli_job_evaluation_download_and_weight_export(tmp_path, transport):
    transport.execute = True
    local = Project.create(tmp_path / "source")
    local.configure(protocol={"timeout": 1})
    assert invoke("upload", archive.export(local, tmp_path / "input.vlab")) == 0
    assert invoke("train", "ppo", "--iterations", 2, "--batch-size", 2, "--device", "cpu") == 0
    p = Project(remote.PROJECT)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and jobs.get_job(p, "PPO_001")["status"] in jobs.ACTIVE:
        time.sleep(0.05)
    assert jobs.get_job(p, "PPO_001")["status"] == "completed"
    assert invoke("status") == invoke("metrics", "PPO_001") == 0
    assert invoke("evaluate", "PPO_001", "--iteration", 1, "--seeds", 204) == 0
    output = tmp_path / "result.vlab"
    assert invoke("download", output, "--job", "PPO_001") == 0
    copy = archive.unpack(output, tmp_path / "returned")
    assert jobs.metrics(copy, "PPO_001") == jobs.metrics(p, "PPO_001")
    (trial,) = copy.runs()
    assert trial["kind"] == "evaluation" and trial["definition"]["seed"] == 204
    if importlib.util.find_spec("torch") is not None:
        from virtlab.pytorch import load_weights

        weights = tmp_path / "第一轮.pt"
        assert invoke("torch-export", "PPO_001", weights, "--iteration", "1") == 0
        assert load_weights(weights).sha256 == jobs.metrics(copy, "PPO_001")[0]["policy_sha256"]
