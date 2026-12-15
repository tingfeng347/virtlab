"""Use the actual desktop command integrator and the offline learning interface together."""

from types import SimpleNamespace

import pytest

from virtlab import jobs
from virtlab.desktop.runtime import Teleop
from virtlab.project import Project
from virtlab.runs import Episode, evaluate

pytestmark = pytest.mark.integration

# A deterministic operator input trace on the default 50 Hz task. Fixed key
# events, without feeding simulator state or the expert controller to Teleop.
KEYS = (
    ("Q", 20, 63),
    ("E", 150, 203),
    ("D", 210, 249),
    ("S", 210, 271),
    ("Q", 300, 347),
    ("E", 382, 429),
)


def test_record_bc_and_evaluate_unseen_positions(tmp_path):
    project = Project.create(tmp_path / "p")
    operator = Teleop(project, 0.2)
    for i in range(500):
        operator.held = {k for k, a, b in KEYS if a <= i < b}
        if i in (124, 360):
            operator.command[3] = 0 if i == 124 else 0.075
        operator.step()
    rid = operator.episode.save()
    assert project.run(rid)["result"]["success"]
    project.annotate(rid, selected=True, segments=[{"label": "放置", "start": 6, "end": 7.65}])
    jid = jobs.submit(project, "bc", detached=False)
    result = evaluate(project, jobs.folder(project, jid) / "policy.json", range(111, 116))
    assert [row["reason"] for row in result] == ["success"] * 5


def test_gamepad_probe_failure_on_wayland_keeps_keyboard_usable(tmp_path, monkeypatch):
    import glfw

    from virtlab import compute, graphics

    monkeypatch.setattr(graphics, "on_wayland", lambda: True)
    probes = []

    def failed(component):
        probes.append(component)
        return {"available": False, "error": "Driver exited with status -11"}

    monkeypatch.setattr(compute, "_isolated", failed)
    monkeypatch.setattr(glfw, "init", lambda: pytest.fail("GLFW must not run in this process"))
    operator = Teleop(Project.create(tmp_path / "lab"), 0.2, gamepad=True)
    assert probes == ["gamepad"] and operator.pad is None
    start = operator.command[1]
    operator.held.add("W")
    operator.step()
    assert operator.command[1] > start


def test_gamepad_activity_through_glfw_interface(tmp_path, monkeypatch):
    import glfw

    project = Project.create(tmp_path / "p")
    monkeypatch.setattr(glfw, "init", lambda: True)
    monkeypatch.setattr(glfw, "poll_events", lambda: None)
    monkeypatch.setattr(glfw, "joystick_is_gamepad", lambda i: i == glfw.JOYSTICK_1)
    state = SimpleNamespace(axes=[1, 0.1, 0, -0.5], buttons=[1, 0])
    monkeypatch.setattr(glfw, "get_gamepad_state", lambda _: state)
    operator = Teleop(project, 0.2, gamepad=True)
    start = operator.command.copy()
    operator.step()
    assert operator.command[0] > start[0] and operator.command[1] == start[1]
    assert operator.command[2] > start[2] and operator.command[3] == 0
    state.buttons = [0, 1]
    operator.step()
    assert operator.command[3] == 0.075


def test_nested_and_short_manual_branches(tmp_path):
    project = Project.create(tmp_path / "p")
    reference = Episode(project, interval=0.2).finish()
    first = Episode.branch(project, reference, 5.4, offset=(0, 0.04)).finish()
    rewind = Episode.branch(project, first, 3.8).finish()
    assert project.run(first)["frames"] == project.run(rewind)["frames"]
    manual = Episode.branch(project, first, 5.2, manual=True)
    for _ in range(35):
        manual.step([0.4, -0.18, 0.25, 0.075])
    user = manual.save()
    assert project.run(user)["result"]["duration"] == pytest.approx(5.9)
    rebranch = Episode.branch(project, user, 5.2, offset=(0.01, 0)).finish()
    repeat = Episode.branch(project, rebranch, 5.2).finish()
    assert project.run(repeat)["frames"] == project.run(rebranch)["frames"]
