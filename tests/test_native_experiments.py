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


@pytest.mark.parametrize("fork", [False, True], ids=["debug", "branch"])
def test_live_protocol_applies_before_the_next_policy_call(project, fork):
    event = Episode(project, interval=0.1)
    if fork:
        event = Episode.branch(project, event.finish(), 0.2)
    event.step()
    assert "joints" in event.frames[-1]["obs"]
    allowed = {"time", "pick", "place"}
    event.definition["state"]["protocol"].update(timeout=0.5, observations=sorted(allowed))
    event.definition["interval"] = 0.2
    received = []

    def policy(obs):
        received.append(set(obs))
        return [0.5, -0.15, 0.25, 0.075]

    event.policy = policy
    saved = project.run(event.finish())
    # The frame used for the first decision predates the narrower authorization.
    assert received[0] == allowed
    assert all(keys == allowed for keys in received)
    assert saved["result"]["duration"] == event.duration == 0.5
    assert len(saved["frames"]) == 26
    assert set(saved["frames"][-1]["obs"]) == allowed
    # Keep the already scheduled checkpoint, then apply the new 0.2 s interval.
    expected = [0, 5, 10, 15, 25] if fork else [0, 5, 15, 25]
    assert sorted(map(int, saved["checkpoints"])) == expected


def test_manual_demo_uses_live_deadline_channels_and_checkpoint_spacing(project):
    event = Episode(project, kind="demo", action_source="manual", interval=0.1)
    command = [0.5, -0.15, 0.25, 0.075]
    event.step(command)
    event.definition["state"]["protocol"].update(timeout=0.5, observations=["grip"])
    event.definition["interval"] = 0.2
    for _ in range(24):
        event.step(command)
    assert event.done
    saved = project.run(event.save())
    assert saved["result"]["duration"] == 0.5
    assert all(set(frame["obs"]) == {"grip"} for frame in saved["frames"][2:])
    assert sorted(map(int, saved["checkpoints"])) == [0, 5, 15, 25]


def test_edits_inside_policy_apply_to_the_next_capture_and_survive_reopening(project):
    event = Episode(project, interval=0.1)
    original = event.policy
    protocol = event.definition["state"]["protocol"]
    received = []

    def policy(obs):
        received.append(set(obs))
        if len(received) == 2:
            protocol.update(timeout=0.5, observations=["time", "pick", "place"])
            event.definition["interval"] = 0.2
        return original(obs)

    event.policy = policy
    rid = event.finish()
    saved = Project(project.root).run(rid)
    assert "joints" in received[1] and "joints" in saved["frames"][1]["obs"]
    assert received[2] == set(saved["frames"][2]["obs"]) == {"time", "pick", "place"}
    assert saved["result"]["duration"] == 0.5
    assert sorted(map(int, saved["checkpoints"])) == [0, 5, 15, 25]
    replay = project.run(Episode.branch(project, rid, 0.3).finish())
    assert replay["frames"] == saved["frames"]


@pytest.mark.parametrize("fork", [False, True], ids=["debug", "branch"])
def test_policy_can_read_its_edited_clock_without_reentering_the_driver(project, fork):
    event = Episode(project, interval=0.1)
    if fork:
        event = Episode.branch(project, event.finish(), 0.2)
    original = event.policy
    start = event.world.time
    observed = []

    def policy(obs):
        protocol = event.definition["state"]["protocol"]
        protocol["timeout"] = start + 0.04
        observed.append((event.duration, event.done))
        if len(observed) == 2:
            protocol["timeout"] = obs["time"]
            assert event.done and event.duration == obs["time"]
            # Clock reads must not submit intermediate edits to the driver.
            protocol["timeout"] = start + 0.04
        return original(obs)

    event.policy = policy
    saved = project.run(event.finish())
    assert observed == [(start + 0.04, False)] * 2
    assert saved["result"]["duration"] == pytest.approx(start + 0.04)
    assert event.done


def test_invalid_edit_consumes_no_frame_and_a_valid_extension_can_resume(project):
    event = Episode(project, interval=0.1)
    protocol = event.definition["state"]["protocol"]
    protocol.update(timeout=0.02, observations=["time", "pick", "place"])
    event.step()
    assert event.done and event.duration == 0.02
    protocol.update(timeout=0.06, observations=["time"])
    with pytest.raises(PermissionError, match="observations"):
        event.step()
    assert event.world.time == 0.02 and len(event.frames) == 2
    protocol["observations"].extend(["pick", "place", "joints"])
    event.definition["interval"] = -1
    with pytest.raises(ValueError, match="interval"):
        event.finish()
    assert event.next_checkpoint == 0.1 and not project.runs()
    event.definition["interval"] = 0.05
    assert not event.done and event.duration == 0.06
    original = event.policy
    observed = []

    def policy(obs):
        observed.append(obs)
        return original(obs)

    event.policy = policy
    saved = project.run(event.finish())
    assert observed[0]["joints"] == saved["frames"][1]["joints"]
    assert "joints" not in saved["frames"][1]["obs"]
    assert saved["result"]["duration"] == 0.06


@pytest.mark.parametrize("widen", [True, False], ids=["grant", "revoke"])
def test_agent_reads_only_recorded_and_still_authorized_observations(project, widen):
    from virtlab.agent import Tools

    narrow = ["time", "pick", "place"]
    wide = [*narrow, "joints"]
    before, after = (narrow, wide) if widen else (wide, narrow)
    project.configure(protocol={"observations": before})
    event = Episode(project)
    event.step()
    event.definition["state"]["protocol"]["observations"] = after
    event.step()
    rid = event.save()
    frame = project.run(rid)["frames"][1]
    assert "joints" in frame  # Raw physics is available even when the observation was withheld.
    assert set(frame["obs"]) == set(before)

    robot = Tools(Project(project.root), "robot")
    request = {"run": rid, "index": 1}
    assert robot.call("observe", request) == {key: frame["obs"][key] for key in narrow}
    assert robot.call("observe", {**request, "keys": ["time"]}) == {"time": frame["time"]}
    with pytest.raises(PermissionError, match="^Observation denied$"):
        robot.call("observe", {**request, "keys": ["time", "joints"]})


def test_reject_policy_edit_before_physics_and_recover_without_a_missing_tick(project):
    event = Episode(project, interval=0.02)
    original = event.policy

    def invalid(obs):
        event.definition["interval"] = float("nan")
        return original(obs)

    event.policy = invalid
    with pytest.raises(ValueError, match="interval"):
        event.finish()
    assert event.world.time == 0 and len(event.frames) == 1 and not project.runs()
    event.definition["interval"] = 0.02
    event.policy = original
    clean = Episode(project, interval=0.02)
    assert project.run(event.finish())["digest"] == project.run(clean.finish())["digest"]


def test_replaying_a_manual_demo_does_not_outlive_its_actions_after_an_edit(project):
    demo = Episode(project, kind="demo", action_source="manual", interval=0.02)
    for _ in range(4):
        demo.step([0.46, -0.20, 0.25, 0.045])
    rid = demo.save()
    replay = Episode.branch(project, rid, 0.02)
    replay.definition["state"]["protocol"]["timeout"] = 2.0
    assert replay.duration == 0.08
    assert project.run(replay.finish())["frames"] == project.run(rid)["frames"]
    takeover = Episode.branch(project, rid, 0.02, manual=True)
    takeover.definition["state"]["protocol"]["timeout"] = 2.0
    assert takeover.duration == 2.0


def test_evaluation_uses_frozen_permissions_and_simulation_deadline(project, monkeypatch):
    received = []

    def learner(obs):
        received.append(set(obs))
        obs["pick"].clear()
        return [0.5, -0.15, 0.25, 0.075]

    monkeypatch.setattr("virtlab.runs.controller", lambda definition: learner)
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    event = Episode(project, kind="evaluation", interval=0.13)
    event.definition["state"]["protocol"]["timeout"] = 0.1
    event.definition["state"]["protocol"]["observations"].append("joints")
    assert event.duration == 1.0
    with pytest.raises(PermissionError):
        event.policy = lambda obs: [0, 0, 0, 0]
    with pytest.raises(PermissionError):
        event.step([0, 0, 0, 0])
    event.step()
    assert received == [{"time", "pick", "place"}]
    assert event.frames[0]["obs"]["pick"] and "joints" not in event.frames[1]["obs"]
    for args in ({"action_source": "manual"}, {"place_offset": (0, 0.01)}):
        with pytest.raises(PermissionError):
            Episode(project, kind="evaluation", **args)


def test_evaluation_keeps_its_starting_definition_when_saved_and_forked(project):
    from virtlab.agent import Tools

    project.configure(protocol={"observations": ["time", "pick", "place"]})
    state = project.state()
    source = {"version": {"seeds": [9]}}
    args = dict(kind="evaluation", seed=9, interval=0.2, state=state, source=source)
    clean = project.run(Episode(project, **args).finish())
    event = Episode(project, **args)
    event.step()

    event.world.config["timeout"] = 0.1
    event.world.config["release_in_bin"] = False
    event.world.scene["cube"].clear()
    event.world.evaluation.collision = True
    event.world.pick[0] = 0.0
    event.world.drive.memory[0] = 0.5
    with pytest.raises(PermissionError):
        event.world.reset()
    with pytest.raises(PermissionError):
        event.world.restore(event.world.snapshot())
    state["scene"]["cube"].clear()
    source["version"]["seeds"].append(10)
    view = event.definition
    view["interval"] = 0.5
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
    assert saved["result"] == clean["result"]
    assert saved["result"]["duration"] == 1.0
    robot = Tools(reopened, "robot")
    assert robot.call("observe", {"run": rid, "index": 0}) == clean["frames"][0]["obs"]
    with pytest.raises(PermissionError):
        robot.call("observe", {"run": rid, "index": 0, "keys": ["joints"]})
    for at in (0.0, 0.4):
        branch = Episode.branch(reopened, rid, at)
        assert reopened.run(branch.finish())["frames"] == clean["frames"]


def test_evaluation_keeps_the_policy_bound_at_start_through_replay(project):
    from virtlab.learning.policy import KNOTS, Policy

    policy = Policy("bc", [[0, 0, 0, 0.16, 0.075]] * KNOTS)
    payload = policy.as_dict()
    args = dict(kind="evaluation", policy=payload, interval=0.2)
    clean = project.run(Episode(project, **args).finish())
    event = Episode(project, **args)
    event.step()
    with pytest.raises(PermissionError):
        event.policy = lambda obs: [0, 0, 0, 0]

    payload["weights"][0][1] = 0.1
    view = event.definition
    view["policy"]["weights"][0][1] = 0.2
    view["policy"]["interface"]["observations"].clear()
    view["policy_sha256"] = "modified"
    exposed = event.policy
    exposed.weights.setflags(write=True)
    exposed.weights[:, 1] = 0.3
    assert event.policy.sha256 == policy.sha256
    rid = event.finish()
    reopened = Project(project.root)
    saved = reopened.run(rid)
    assert saved["definition"]["policy"] == policy.as_dict()
    assert saved["definition"]["policy_sha256"] == policy.sha256
    assert saved["digest"] == clean["digest"]
    branch = Episode.branch(reopened, rid, 0.4)
    assert reopened.run(branch.finish())["frames"] == clean["frames"]
    edited = Episode.branch(reopened, rid, 0.4)
    edited.policy = lambda obs: [0.5, -0.15, 0.25, 0.075]
    edited.step()
    assert edited.frames[-2]["action"] == [0.5, -0.15, 0.25, 0.075]
    assert reopened.run(rid)["digest"] == clean["digest"]


def test_evaluation_batch_keeps_one_policy_and_source_for_all_seeds(project, monkeypatch):
    from virtlab.learning import Policy
    from virtlab.runs import evaluate

    policy = Policy("ppo", [0, 1])
    payload = policy.as_dict()
    source = {"model": {"version": 1}}
    record = project.record

    def change_inputs_after_save(*args, **kwargs):
        rid = record(*args, **kwargs)
        source["model"]["version"] = 2
        payload["weights"][0] = 1
        return rid

    monkeypatch.setattr(project, "record", change_inputs_after_save)
    results = evaluate(project, payload, [12, 13], source=source)
    assert [r["seed"] for r in results] == [12, 13]
    for result in results:
        saved = project.run(result["id"])["definition"]
        assert saved["source"] == {"model": {"version": 1}}
        assert saved["policy_sha256"] == policy.sha256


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


def test_wrapping_a_shifted_branch_applies_the_offset_once(project):
    project.configure(protocol={"timeout": 4.7})
    rid = Episode(project, interval=0.1).finish()
    baseline = Episode.branch(project, rid, 4.5, offset=(0, 0.03))
    expected = project.run(baseline.finish())
    branch = Episode.branch(project, rid, 4.5, offset=(0, 0.03))
    original = branch.policy
    seen = []

    def log_policy(obs):
        action = original(obs)
        seen.append(action)
        return action

    branch.policy = log_policy
    assert branch.policy is log_policy
    index = len(branch.frames) - 1
    branch.step()
    assert branch.frames[index]["action"] == seen[0]
    assert project.run(branch.finish())["frames"] == expected["frames"]
    assert seen == [frame["action"] for frame in expected["frames"][index:-1]]

    replaced = Episode.branch(project, rid, 4.5, offset=(0, 0.03))
    command = [0.5, -0.15, 0.25, 0.075]
    replaced.policy = lambda obs: command
    replaced.step()
    assert replaced.frames[index]["action"] == command


def test_custom_branch_policy_rejects_recursive_stepping_and_retries(project):
    parent = Episode(project, interval=0.1).finish()
    branch = Episode.branch(project, parent, 0.2)
    original = branch.policy
    before = deepcopy(branch.frames)
    branch.policy = lambda obs: branch.step()
    with pytest.raises(RuntimeError, match="already running"):
        branch.finish()
    assert branch.frames == before
    branch.policy = original
    assert project.run(branch.finish())["frames"] == project.run(parent)["frames"]


def test_manual_replay_wrapper_advances_only_after_a_successful_capture(project, monkeypatch):
    demo = Episode(project, kind="demo", action_source="manual", interval=0.02)
    for step in range(5):
        demo.step([0.46, -0.2, 0.25, 0.04 + step * 0.001])
    rid = demo.save()
    replay = Episode.branch(project, rid, 0.02)
    original = replay.policy
    commands = []

    def log_command(obs):
        commands.append(original(obs))
        return commands[-1]

    replay.policy = log_command
    replay.definition["state"]["protocol"]["timeout"] = 1.5
    assert replay.duration == 0.1
    with monkeypatch.context() as patch:

        def reject():
            raise OSError("recorder unavailable")

        patch.setattr(replay.world, "snapshot", reject)
        with pytest.raises(OSError, match="recorder unavailable"):
            replay.step()
        with pytest.raises(RuntimeError, match="pending"):
            replay.finish()
    assert len(commands) == 1
    replay.append()
    saved = project.run(replay.finish())
    assert saved["frames"] == project.run(rid)["frames"]
    assert commands == [frame["action"] for frame in saved["frames"][1:-1]]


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
