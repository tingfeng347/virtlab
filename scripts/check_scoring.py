"""Offline scoring checks. Run python scripts/check_scoring.py --out NEW_DIRECTORY."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import archive
from virtlab.learning import Policy
from virtlab.learning.policy import KNOTS
from virtlab.physics import PandaWorld, expert_action
from virtlab.physics.scoring import BOTH, FLOOR, LEFT, RIGHT, Evaluation
from virtlab.project import Project
from virtlab.runs import Episode, environment, evaluate, make_world

OBSERVATIONS = ["time", "pick", "place"]


def ramp(t, start, end):
    return min(1, max(0, (t - start) / (end - start)))


def retry(world, t, height):
    """Descend with open fingers, close, lift, lower, then release."""
    x, y, _ = world.observe()["place"]
    z = 0.21 - 0.18 * ramp(t, 0, 0.7)
    z += height * (ramp(t, 1.25, 1.8) - ramp(t, 1.87, 2.43))
    return [x, y, z, 0 if 0.84 <= t < 2.57 else 0.075]


def command(world, case):
    t = world.time
    a = world.expert()
    if case == "late_throw":
        if t >= 7.6:
            a[2:] = [0.031 + 0.145 * ramp(t, 8.14, 8.85), 0 if 7.83 <= t < 8.95 else 0.075]
    elif case == "rebound":
        if t >= 4.3:
            a[2] = 0.21 + 0.08 * min(1, (t - 4.3) / 1.4)
        if t >= 6:
            a[3] = 0.08
    elif case.startswith("push"):
        single = case == "push_one"
        y = 0.075 - 0.238 * ramp(t, 1.6, 3.15)
        z = 0.135 + 0.07 * (1 - ramp(t, 0, 1.15)) + 0.095 * ramp(t, 3.3, 4)
        return [0.492 if single else 0.53, y, z, 0.06 if single else 0]
    elif t >= 6:
        a[2:] = [0.21, 0.08]
        if t >= 6.4 and case != "throw":
            return retry(world, t - 6.4, 0.012 if case == "pinch_only" else 0.105)
    return a


def simulate(world, case, reason, expected_releases):
    # Independently track the first opening after each qualified lift using raw
    # contacts. Only a new two-finger lift can arm another release.
    initial = world.frame()["cube"][2]
    armed = False
    releases, events = [], {}
    for _ in range(round(world.frequency * world.config["timeout"])):
        obs = world.step(command(world, case))
        flags = world.runtime.events.value
        inside = world.score()["inside"]
        z = float(world.data.body("cube").xpos[2])
        sample = {"time": world.time, "height": z, "inside": inside, "contacts": flags}
        if flags & (LEFT | RIGHT):
            events.setdefault("first_finger", sample)
        if flags & BOTH:
            if releases:
                events.setdefault("second_grasp", sample)
            if z - initial >= 0.05:
                armed = True
        if armed and obs["grip"] > 0.047 and not flags & (LEFT | RIGHT):
            releases.append(sample)
            armed = False
        if inside and flags & FLOOR:
            events.setdefault("in_bin_on_floor", sample)
        if not inside and "in_bin_on_floor" in events:
            events.setdefault("exit_after_contact", sample)

    result = world.score()
    assert [r["inside"] for r in releases] == expected_releases, (case, releases)
    assert result["reason"] == reason and result["success"] == (reason == "success"), (case, result)
    assert result["inside"] == (case != "rebound") and not result["collision"], (case, result)
    assert "in_bin_on_floor" in events, case
    if case.startswith("push"):
        assert "first_finger" in events and not result["lifted"]
    elif case == "rebound":
        assert "exit_after_contact" in events and result["stable"] == 0
    elif case != "throw":
        assert "second_grasp" in events
    return {"events": events, "releases": releases, "result": result}


def formal_branch(tmp, bundle, seeds):
    """A scripted challenge encoded in the portable trajectory format. No training takes place."""
    project = Project.create(tmp / "project")
    project.configure(protocol={"observations": OBSERVATIONS})
    assert project.state()["protocol"]["release_in_bin"]

    def knot(t):
        x, _, z, gap = expert_action(dict(time=t, pick=(0, 0, 0.02), place=(1, 0, 0.028)))
        return [x, 0, 0, z - 0.02, gap] if t < 6 else [1, 0, 0, 0.19, 0.08]

    fixture = Policy("bc", np.array([knot(t) for t in np.linspace(0, 10, KNOTS)]))
    path = tmp / "trajectory.json"
    fixture.save(path)
    trials = evaluate(project, path, seeds)
    for trial in trials:
        row = project.run(trial["id"])
        assert row["kind"] == "evaluation" and row["definition"]["policy_sha256"] == fixture.sha256
        assert all(set(f["obs"]) == set(OBSERVATIONS) for f in row["frames"])
        assert trial["inside"] and not trial["collision"] and not trial["success"]
        assert trial["reason"] == "early_release", trial
        # Independently locate the release in a fresh world. Final containment
        # alone cannot establish where the gripper opened.
        state = row["definition"]["state"]
        world = make_world(project, state, trial["seed"])
        for frame in row["frames"][:-1]:
            world.step(frame["action"])
            if world.score()["released"]:
                break
        box = state["scene"]["bin"]
        height = world.frame()["cube"][2]
        released = world.score()
        assert released["released"] and not released["inside"]
        assert height > box["position"][2] + box["size"][2] / 2
        trial["first_release"] = {"time": world.time, "height": height, "inside": released["inside"]}

    # The block has already settled after an invalid release. Compare the
    # untouched continuation with a manual branch that lifts the cube again.
    parent = trials[0]["id"]
    fork = Episode.branch(project, parent, 7, manual=True)
    assert fork.world.score()["reason"] == "early_release"
    while not fork.done:
        fork.step(retry(fork.world, (fork.world.time - 7) * 1.24, 0.105))
    branch = fork.save()
    assert project.run(branch)["result"]["success"]
    restored = archive.unpack(archive.export(project, bundle, run=branch), tmp / "restored")
    assert [r["id"] for r in restored.runs()] == [parent, branch]
    for rid in (parent, branch):
        saved = restored.run(rid)
        assert saved == project.run(rid)
        replay = restored.run(Episode.branch(restored, rid, 7).finish())
        assert replay["frames"] == saved["frames"] and replay["result"] == saved["result"]
    return {
        "fixture": "Hand-authored trajectory in BC format",
        "sha256": fixture.sha256,
        "trials": trials,
        "branch": {"id": branch, "parent": parent, "from": 7, "result": restored.run(branch)["result"]},
        "bundle": bundle.name,
        "verified": "Exact recordings, replayed frames and recomputed scores for both runs",
    }


def boundary():
    """Synthetic scorer events only. Verify contact and gap thresholds separately."""
    task = Evaluation(initial_z=0.02)

    def tick(t, flags, gap, inside):
        task.update(
            height=0.028 if inside else 0.12,
            events=flags,
            gap=gap,
            inside=inside,
            speed=0,
            error=0,
            work=0,
            dt=0.1,
            time=t,
            stable_time=0.5,
        )

    tick(0.1, BOTH, 0.04, False)
    tick(0.2, LEFT, 0.075, False)
    tick(0.3, 0, 0.047, False)
    for i in range(5):
        tick(0.4 + 0.1 * i, FLOOR, 0.075, True)
    result = task.score(10)
    assert result["success"], result
    return {
        "fixture": "Outside the bin one finger remains in contact, then gap is exactly 47 mm. First clear opening is inside.",
        "result": result,
    }


def run(tmp, bundle):
    report = {"environment": environment(), "formal": formal_branch(tmp, bundle, [20001, 20002, 20003])}
    world = PandaWorld()
    cases = {}
    for name, inside in {
        "throw": [False],
        "pinch_only": [False],
        "lift_and_replace": [False, True],
        "late_throw": [True, False],
    }.items():
        world.reset()
        cases[name] = simulate(world, name, "success" if inside[-1] else "early_release", inside)
    report["default_physics"] = cases

    # Raise the spare block to let a finger push the cube directly over the rim.
    support = {
        "spare": {"position": [0.53, 0, 0.062], "size": [0.18, 0.257, 0.124], "fixed": True},
        "cube": {"position": [0.53, 0, 0.144]},
    }
    project = Project.create(tmp / "support")
    project.edit(support)
    world = make_world(project, project.state())
    report["edited_scene"] = {"patch": support}
    for name, reason in (("push_one", "no_grasp"), ("push_two", "not_lifted")):
        world.reset()
        report["edited_scene"][name] = simulate(world, name, reason, [])

    # Only this isolated stress probe changes a MuJoCo contact parameter.
    # No positions, velocities, or scorer state are injected into the simulation.
    world = PandaWorld()
    floor = world.model.geom("bin_floor")
    floor.solref[:] = [0.025, 0.05]
    floor.priority[0] = 2
    report["low_damping_stress"] = {
        "modified_floor": {"solref": floor.solref.tolist(), "priority": 2},
        **simulate(world, "rebound", "outside_bin", [False]),
    }
    report["synthetic_events"] = boundary()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for the JSON report and .vlab branch")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable assertions")
    with TemporaryDirectory() as work:
        tmp = Path(work)
        target = args.out or tmp
        if args.out:
            target.mkdir(parents=True)
        report = run(tmp, target / "release.vlab")
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        if args.out:
            (target / "summary.json").write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
