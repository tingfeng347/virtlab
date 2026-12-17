"""Execution concurrency must preserve the existing learner and recovery boundary."""

import importlib.util
import json
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np
import pytest

from virtlab.learning import Policy, train
from virtlab.learning.episodes import Episodes
from virtlab.learning.profiling import TrainingProfile
from virtlab.learning.sampling import CpuSlots, EpisodePool, cpu_budget


def _files(directory):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*.json")
        if path.name not in ("execution.json", "profile.json")
    }


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", "torch:cpu", "cuda:0"])
def test_parallel_and_changed_worker_resume_are_byte_identical(tmp_path, device):
    if device != "cpu":
        if importlib.util.find_spec("torch") is None:
            pytest.skip("Optional PyTorch runtime is absent")
        import torch

        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    args = dict(seed=42, iterations=3, options={"device": device, "batch_size": 8})
    reference = tmp_path / "reference"
    expected = train("ppo", reference, **args)
    assert expected["steps"] == 12000
    for workers in (2, 4, 8):
        path = tmp_path / f"parallel-{workers}"
        result = train("ppo", path, workers=workers, **args)
        assert result == expected
        assert _files(path) == _files(reference)
        other = tmp_path / f"resume-{workers}"
        first = train("ppo", other, workers=workers, callback=lambda _: False, **args)
        assert first["iteration"] == 1
        resumed = train("ppo", other, workers=1 if workers != 2 else 4, resume=True, **args)
        assert resumed == expected
        assert _files(other) == _files(reference)
    assert not any(t.name.startswith("virtlab-sampling") for t in threading.enumerate())


@pytest.mark.integration
def test_parallel_trials_preserve_actions_observations_states_and_scores(monkeypatch):
    original = Episodes.run

    def recorded(self, *args, **kwargs):
        return original(self, *args, **{**kwargs, "record": True})

    monkeypatch.setattr(Episodes, "run", recorded)
    tasks = [
        (Policy("ppo", np.array([a, b])), seed)
        for a, b, seed in [(0.1, 0.2, 11), (-0.3, 1.0, 12), (0.2, -0.5, 13)]
    ]
    with EpisodePool(Episodes(), 1) as serial:
        expected = serial.run_many(tasks, split="train")
    with EpisodePool(Episodes(), 3) as parallel:
        actual = parallel.run_many(tasks, split="train")
    assert actual == expected
    assert all(len(trial["frames"]) == 501 for trial in actual)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["failure", "cancel"])
def test_incomplete_update_is_never_saved_and_workers_are_joined(tmp_path, monkeypatch, mode):
    args = dict(seed=7, iterations=3, config={"timeout": 2}, options={"batch_size": 4})
    reference = tmp_path / "reference"
    train("ppo", reference, **args)
    directory = tmp_path / mode
    armed, cancelled = threading.Event(), threading.Event()
    original = Policy.__call__

    def interrupt(self, obs):
        if armed.is_set() and obs["time"] >= 0.2:
            if mode == "failure":
                raise RuntimeError("sampling failure")
            cancelled.set()
        return original(self, obs)

    monkeypatch.setattr(Policy, "__call__", interrupt)

    def completed(_metric):
        armed.set()
        return True

    error = RuntimeError if mode == "failure" else CancelledError
    with pytest.raises(error, match="sampling failure|cancelled"):
        train("ppo", directory, workers=4, callback=completed, cancel=cancelled.is_set, **args)
    assert [p.name for p in (directory / "checkpoints").glob("*.json")] == ["step_000001.json"]
    assert not any(t.name.startswith("virtlab-sampling") for t in threading.enumerate())
    monkeypatch.setattr(Policy, "__call__", original)
    train("ppo", directory, workers=2, resume=True, **args)
    assert _files(directory) == _files(reference)


def test_cpu_slots_limit_threads_and_release_after_failure(tmp_path):
    slots = CpuSlots(1, tmp_path)
    acquired, release = threading.Event(), threading.Event()
    second = threading.Event()

    def first():
        with slots.acquire(lambda: False):
            acquired.set()
            assert release.wait(3)
            raise RuntimeError("release on exception")

    def following():
        with slots.acquire(lambda: False):
            second.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(first)
        assert acquired.wait(3)
        b = executor.submit(following)
        assert not second.wait(0.1)
        release.set()
        with pytest.raises(RuntimeError, match="release on exception"):
            a.result(timeout=3)
        b.result(timeout=3)
    assert second.is_set()


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("task_count", [1, 2])
def test_cancel_on_final_control_call_discards_completed_rollout(workers, task_count):
    cancelled = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def policy(obs):
        nonlocal calls
        with calls_lock:
            calls += 1
            if calls == task_count:
                cancelled.set()
        return [0.4, 0, 0.15, 0.075]

    tasks = [(policy, seed) for seed in range(task_count)]
    with EpisodePool(Episodes(config={"timeout": 0.02}), workers, cancel=cancelled.is_set) as pool:
        with pytest.raises(CancelledError, match="cancelled"):
            pool.run_many(tasks, split="train")


def test_cancel_on_final_serial_control_call_saves_no_update(tmp_path, monkeypatch):
    cancelled = threading.Event()
    original = Policy.__call__
    calls = 0

    def policy(self, obs):
        nonlocal calls
        calls += 1
        if calls == 2:
            cancelled.set()
        return original(self, obs)

    monkeypatch.setattr(Policy, "__call__", policy)
    with pytest.raises(CancelledError, match="cancelled"):
        train(
            "ppo",
            tmp_path,
            iterations=1,
            workers=1,
            config={"timeout": 0.02},
            options={"batch_size": 2},
            cancel=cancelled.is_set,
        )
    assert not list((tmp_path / "checkpoints").glob("*.json"))
    assert not (tmp_path / "policy.json").exists()


@pytest.mark.parametrize("workers", [1, 4])
def test_cancel_during_parameter_update_preserves_checkpoint_and_can_resume(
    tmp_path, monkeypatch, workers
):
    training = importlib.import_module("virtlab.learning.train")
    original = training.ppo_update
    args = dict(seed=7, iterations=3, config={"timeout": 0.2}, options={"batch_size": 4})
    reference, interrupted = tmp_path / "reference", tmp_path / "interrupted"
    train("ppo", reference, **args)
    cancelled = threading.Event()
    calls = 0

    def update(*values):
        nonlocal calls
        result = original(*values)
        calls += 1
        if calls == 2:
            cancelled.set()
        return result

    monkeypatch.setattr(training, "ppo_update", update)
    with pytest.raises(CancelledError, match="cancelled"):
        train("ppo", interrupted, workers=workers, cancel=cancelled.is_set, **args)
    assert calls == 2
    assert [path.name for path in (interrupted / "checkpoints").glob("*.json")] == ["step_000001.json"]
    assert (interrupted / "checkpoints/step_000001.json").read_bytes() == (
        reference / "checkpoints/step_000001.json"
    ).read_bytes()
    assert json.loads((interrupted / "policy.json").read_text())["iteration"] == 1
    assert not any(thread.name.startswith("virtlab-sampling") for thread in threading.enumerate())
    monkeypatch.setattr(training, "ppo_update", original)
    train("ppo", interrupted, workers=4 if workers == 1 else 1, resume=True, **args)
    assert _files(interrupted) == _files(reference)


def test_cpu_slot_process_death_releases_budget_and_wait_can_cancel(tmp_path):
    source = (
        "import sys; from virtlab.learning.sampling import CpuSlots; "
        "slot=CpuSlots(1,sys.argv[1]); guard=slot.acquire(lambda:False); "
        "guard.__enter__(); print('locked',flush=True); sys.stdin.read()"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", source, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        cancelled = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:

            def wait():
                with CpuSlots(1, tmp_path).acquire(cancelled.is_set):
                    pytest.fail("CPU slot exceeded its capacity")

            pending = executor.submit(wait)
            cancelled.set()
            with pytest.raises(CancelledError):
                pending.result(timeout=3)
        process.kill()
        process.wait(timeout=5)
        with CpuSlots(1, tmp_path).acquire(lambda: False):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()


@pytest.mark.parametrize("workers", [True, 0, -1, 33, 1.5, "2"])
def test_invalid_workers_do_not_create_training_files(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        train("ppo", tmp_path, workers=workers)
    assert not list(tmp_path.iterdir())


def test_budget_and_profile_are_execution_only(tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTLAB_CPU_BUDGET", "2")
    profile = TrainingProfile()
    with EpisodePool(Episodes(), 8, profile=profile) as pool:
        assert pool.workers == 2
    train(
        "ppo",
        tmp_path / "a",
        iterations=1,
        config={"timeout": 0.2},
        options={"batch_size": 2},
        workers=4,
        profile=tmp_path / "a/profile.json",
    )
    train(
        "ppo",
        tmp_path / "b",
        iterations=1,
        config={"timeout": 0.2},
        options={"batch_size": 2},
        workers=1,
    )
    assert _files(tmp_path / "a") == _files(tmp_path / "b")
    report = json.loads((tmp_path / "a/profile.json").read_text())
    assert report["stages"]["world_step"]["calls"] == 20
    assert report["stages"]["checkpoint_write"]["calls"] == 1
    assert report["wall_seconds"] > 0
    for value in ("bad", "0", "33"):
        monkeypatch.setenv("VIRTLAB_CPU_BUDGET", value)
        with pytest.raises(ValueError, match="VIRTLAB_CPU_BUDGET"):
            cpu_budget()
