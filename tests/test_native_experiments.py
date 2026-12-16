"""Native episode driver with real MuJoCo frames and Python host failures."""

from copy import deepcopy

import pytest

from virtlab.project import Project
from virtlab.runs import Episode, can_branch_at


@pytest.fixture
def project(tmp_path):
    p = Project.create(tmp_path / "lab")
    p.configure(protocol={"timeout": 1.0})
    return p


def test_retry_failed_publication_does_not_repeat_action(project, monkeypatch):
    capture = Episode(project, interval=0.02)
    clean = Episode(project, interval=0.02)
    initial = deepcopy(capture.frames)
    with monkeypatch.context() as patch:

        def reject():
            raise OSError("recorder unavailable")

        patch.setattr(capture.world, "snapshot", reject)
        with pytest.raises(OSError, match="recorder unavailable"):
            capture.step()
        assert capture.frames == initial and capture.next_checkpoint == 0.02
        assert capture.world.time == 0.02
        with pytest.raises(ValueError, match="Unrecorded"):
            capture.save()
        with pytest.raises(RuntimeError, match="pending"):
            capture.step()
    capture.append()
    assert capture.world.time == capture.frames[-1]["time"] == 0.02
    assert capture.next_checkpoint == 0.04
    assert project.run(capture.finish())["digest"] == project.run(clean.finish())["digest"]


def test_propagate_callback_errors_without_consuming_a_step(project):
    event = Episode(project)
    first = deepcopy(event.frames)
    original = event.policy

    def reenter(obs):
        event.step()

    event.policy = reenter
    with pytest.raises(RuntimeError, match="already running"):
        event.finish()
    for bad in ([1, 2, 3], [float("inf"), 2, 3, 4]):
        event.policy = lambda obs: bad
        with pytest.raises(ValueError, match="finite"):
            event.step()
    assert first == event.frames and not project.runs()
    assert event.world.time == event.frames[-1]["time"] == 0.0
    event.policy = original
    event.step()
    assert len(event.frames) == 2


def test_evaluation_uses_frozen_permissions_and_simulation_deadline(project):
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    event = Episode(project, kind="evaluation", interval=0.13)
    event.definition["state"]["protocol"]["timeout"] = 0.1
    event.definition["state"]["protocol"]["observations"].append("joints")
    assert event.duration == 1.0
    received = []

    def learner(obs):
        received.append(set(obs))
        obs["pick"].clear()
        return [0.5, -0.15, 0.25, 0.075]

    event.policy = learner
    with pytest.raises(PermissionError):
        event.step([0, 0, 0, 0])
    event.step()
    assert received == [{"time", "pick", "place"}]
    assert event.frames[0]["obs"]["pick"] and "joints" not in event.frames[1]["obs"]
    for args in ({"action_source": "manual"}, {"place_offset": (0, 0.01)}):
        with pytest.raises(PermissionError):
            Episode(project, kind="evaluation", **args)


def test_evaluation_keeps_its_starting_definition_when_saved_and_forked(project):
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    state = project.state()
    source = {"version": {"seeds": [9]}}
    args = dict(kind="evaluation", seed=9, interval=0.2, state=state, source=source)
    clean = project.run(Episode(project, **args).finish())
    event = Episode(project, **args)
    event.step()

    state["scene"]["cube"].clear()
    source["version"]["seeds"].append(10)
    view = event.definition
    view["state"]["protocol"]["timeout"] = 0.1
    view["state"]["protocol"]["observations"].append("joints")
    view["source"]["version"]["seeds"].clear()
    view["controller"] = "idle"
    view["pick_offset"][0] = 0.04
    view["state"]["scene"]["cube"].clear()
    with pytest.raises(AttributeError):
        event.kind = "debug"
    assert event.definition == clean["definition"]

    rid = event.finish()
    reopened = Project(project.root)
    saved = reopened.run(rid)
    assert saved["definition"] == clean["definition"]
    assert saved["checkpoints"] == clean["checkpoints"]
    assert saved["frames"] == clean["frames"]
    assert saved["result"]["duration"] == 1.0
    for at in (0.0, 0.4):
        branch = Episode.branch(reopened, rid, at)
        assert reopened.run(branch.finish())["frames"] == clean["frames"]


def test_branch_previews_and_legacy_shift_are_exact(tmp_path):
    p = Project.create(tmp_path / "lab")
    p.configure(protocol={"timeout": 5.5})
    root = Episode(p, interval=0.1).finish()
    shifted = Episode.branch(p, root, 4.5, offset=(0, 0.03))
    before = shifted.policy(shifted.frames[-1]["obs"])
    shifted.step()
    assert shifted.frames[-2]["action"] == before
    shifted.definition["post_offset"] = shifted.definition.pop("offset_history")[0][1]
    legacy = shifted.finish()
    stored = p.run(legacy)["definition"]
    assert stored["post_offset"] == [0, 0.03] and "offset_history" not in stored
    again = Episode.branch(p, legacy, 4.1)
    assert again.definition["offset_history"] == [[4.5, [0, 0.03]]]
    assert p.run(again.finish())["frames"] == p.run(legacy)["frames"]


def test_manual_replay_previews_and_terminal_rules(project):
    demo = Episode(project, kind="demo", action_source="manual", interval=0.2)
    command = [0.46, -0.20, 0.25, 0.045]
    for _ in range(10):
        demo.step(command)
    rid = demo.save()
    run = project.run(rid)
    assert not can_branch_at(run, 0.2, manual=False)
    assert can_branch_at(run, 0.2, manual=True)
    auto = Episode.branch(project, rid, 0)
    assert auto.policy({}) == command
    assert project.run(auto.finish())["frames"] == run["frames"]
    with pytest.raises(ValueError, match="earlier"):
        Episode.branch(project, rid, 0.2)
    live = Episode.branch(project, rid, 0.2, manual=True)
    assert live.policy is None and live.duration == 1.0
    with pytest.raises(ValueError, match="遥操作"):
        live.step()
    live.step(command)
    assert project.run(live.save())["result"]["duration"] == pytest.approx(0.22)


def test_training_driver_uses_measured_time_and_reports_bad_clocks():
    from virtlab._experiments import rollout, rollout_limit

    # Nearest 500 Hz physics ticks for a nominal 60 Hz controller.
    times = iter([0.016, 0.034, 0.050])
    assert rollout(0.0, 0.050, rollout_limit(0.050, 60), times.__next__) == 3
    with pytest.raises(RuntimeError, match="clock"):
        rollout(0.0, 0.050, 4, lambda: 0.0)
    with pytest.raises(StopIteration):
        rollout(0.0, 0.050, 4, times.__next__)
    with pytest.raises(ValueError, match="timeout"):
        rollout_limit(float("nan"), 25)


def test_fused_training_records_detach_policy_inputs_and_sensor_vectors():
    from virtlab.learning.episodes import Episodes
    from virtlab.physics import expert_action

    def learner(obs):
        command = expert_action(obs)
        obs["pick"].clear()
        obs["joints"][0] = float("nan")
        return command

    records = Episodes(config={"timeout": 0.05, "frequency": 60}).run(
        learner, 42, split="test", record=True
    )
    assert records["steps"] == 3
    frames = records["frames"]
    assert [f["time"] for f in frames] == [0.0, 0.016, 0.034, 0.05]
    assert [f["effective"] for f in frames[:-1]] == [f["time"] for f in frames[1:]]
    assert frames[-1]["action"] is None
    for frame in frames:
        assert frame["pick"] == frame["obs"]["pick"] and len(frame["pick"]) == 3
        assert frame["obs"]["joints"] == frame["joints"]
        assert frame["obs"]["pick"] is not frame["pick"]


def test_legacy_manual_replay_needs_only_actions_after_the_checkpoint(project):
    episode = Episode(project, kind="demo", action_source="manual", interval=0.2)
    for _ in range(12):
        episode.step([0.46, -0.2, 0.25, 0.045])
    # Old imports may only contain an action stream from the resume point.
    episode.frames[0].pop("action")
    rid = episode.save()
    parent = project.run(rid)
    child = Episode.branch(project, rid, 0.2)
    assert project.run(child.finish())["frames"] == parent["frames"]
    with pytest.raises(ValueError, match="保存点"):
        Episode.branch(project, rid, 0.0)
    assert Episode.branch(project, rid, 0.0, manual=True).policy is None
    assert can_branch_at({"definition": parent["definition"]}, 0.2, manual=True)
