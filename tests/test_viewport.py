"""Offscreen Qt rendering and interaction against physical, not drawn, poses."""

import json
import os

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from virtlab.desktop.common import theme
from virtlab.desktop.viewport import Viewport
from virtlab.physics import PandaWorld, default_scene
from virtlab.robots import RobotSession, builtin

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class Host:
    def __init__(self):
        self.scene = default_scene()
        self.ui = {"scene_selection": "bin", "debug_selection": "cube", "hidden": []}
        self.prefs = {"theme": "dark", "resolution": 100, "msaa": 4}
        self.colors = theme(self.prefs)
        self.recording = False
        self.edits = []
        self.teleop = []
        self.selected = []
        self.english = False

    def t(self, zh, en):
        return en if self.english else zh

    def select(self, key):
        self.selected.append(key)

    def edit(self, key, patch):
        self.edits.append((key, patch))

    def teleop_target(self, *args):
        self.teleop.append(args)


@pytest.fixture(scope="module")
def panda():
    return PandaWorld()


@pytest.fixture
def show(qtbot):
    created = []

    def load(world, mode="scene", host=None):
        host = host or Host()
        widget = Viewport(host, mode)
        created.append(widget)
        qtbot.addWidget(widget)
        widget.resize(977, 683)
        widget.display(world.model, world.frame())
        widget.show()
        qtbot.waitUntil(lambda: not widget.image.isNull() or bool(widget.error))
        assert not widget.error
        widget.grab()
        return widget

    yield load
    for widget in created:
        widget.dispose()


def _point(view, name):
    point = view.renderer.projection.point(view.renderer.data.body(name).xpos)
    return point.toPoint()


def _drag(view, start, end, button=Qt.LeftButton, modifier=Qt.NoModifier):
    QTest.mousePress(view, button, modifier, start)
    QTest.mouseMove(view, end)
    QTest.mouseRelease(view, button, modifier, end)


def test_transform_preview_and_picking_are_separate_from_simulation(show, panda, qtbot):
    scene = show(panda)
    original = panda.snapshot()
    block = _point(scene, "cube")
    assert scene.renderer.pick(block)[0] == "cube"
    QTest.mouseClick(scene, Qt.LeftButton, pos=block)
    assert scene.host.selected[-1] == "cube"
    start = _point(scene, "bin")
    assert scene.renderer.pick(start)[0] == "bin"
    for tool, field in (("move", "position"), ("rotate", "rotation"), ("scale", "size")):
        if tool == "scale":
            scene.tool(tool)
        else:
            QTest.mouseClick(scene.buttons[tool], Qt.LeftButton)
        assert scene.active == tool
        before = scene.image.copy()
        QTest.mousePress(scene, Qt.LeftButton, pos=start)
        QTest.mouseMove(scene, start + QPoint(21, -7))
        qtbot.waitUntil(lambda: before != scene.image or bool(scene.error))
        assert not scene.error
        assert scene.preview[2][field] != scene.host.scene["bin"][field]
        assert panda.snapshot() == original
        QTest.mouseRelease(scene, Qt.LeftButton, pos=start + QPoint(21, -7))
        assert scene.host.edits[-1][0] == "bin"
        assert field in scene.host.edits[-1][1]
        qtbot.waitUntil(lambda: not scene._draw_timer.isActive())
        assert not scene.error and not scene.preview
        src = np.frombuffer(before.constBits(), dtype=np.uint8).reshape((before.height(), -1))
        dst = np.frombuffer(scene.image.constBits(), dtype=np.uint8).reshape((before.height(), -1))
        diff = src[:, : before.width() * 3] != dst[:, : scene.image.width() * 3]
        # GPU MSAA may differ at a handful of edges on subsequent passes.
        assert diff.mean() < 0.005
        np.testing.assert_allclose(scene.renderer.data.body("bin").xpos, panda.data.body("bin").xpos)
    assert len(scene.host.edits) == 3
    QTest.mousePress(scene, Qt.LeftButton, pos=start)
    QTest.mouseMove(scene, start + QPoint(32, 32))
    QTest.keyClick(scene, Qt.Key_Escape)
    QTest.mouseRelease(scene, Qt.LeftButton, pos=start + QPoint(32, 32))
    assert len(scene.host.edits) == 3
    assert panda.snapshot() == original


def test_view_and_camera_persist_through_theme_and_language(show, panda, qtbot):
    view = show(panda)
    start = QPoint(680, 230)
    default = view.view.copy()
    _drag(view, start, start + QPoint(44, 8), Qt.RightButton)
    assert view.view["azimuth"] != default["azimuth"]
    _drag(view, start, start + QPoint(48, 14), Qt.MiddleButton)
    assert view.view["target"] != default["target"]
    view.tool("focus")
    assert view.view["target"] == view.host.scene["bin"]["position"]
    saved = json.loads(json.dumps(view.view))
    view.dispose()
    host = view.host
    host.english = True
    host.prefs["theme"] = "light"
    host.colors = theme(host.prefs)
    other = show(panda, host=host)
    assert other.view == saved
    assert other.menus[0].text().startswith("Perspective")
    QTest.mouseClick(other.menus[0], Qt.LeftButton)
    menu = next(menu for menu in other.findChildren(QMenu) if menu.isVisible())
    menu.actions()[1].trigger()
    menu.close()
    qtbot.waitUntil(lambda: other.renderer.projection.ortho)
    assert other.view["ortho"]
    assert other.renderer.pick(_point(other, "bin"))[0] == "bin"
    other.reset_view()
    qtbot.waitUntil(lambda: not other.renderer.projection.ortho)
    assert other.view == default


def test_measure_visibility_and_render_controls(show, panda, qtbot):
    view = show(panda)
    cube = _point(view, "cube")
    spare = _point(view, "spare")
    QTest.mouseClick(view.buttons["measure"], Qt.LeftButton)
    for pos in (cube, spare):
        QTest.mouseClick(view, Qt.LeftButton, pos=pos)
    assert len(view.measurements) == 2
    view.grab()
    distance = np.linalg.norm(np.subtract(*view.measurements))
    assert 0.26 < distance < 0.39
    view.host.ui["hidden"] = ["cube", "arm"]
    view.display(panda.model, panda.frame())
    qtbot.waitUntil(lambda: "cube" not in view.renderer.segment_keys.values())
    assert view.renderer.pick(cube)[0] != "cube"
    assert "arm" not in view.renderer.segment_keys.values()
    for style in ("wire", "collision", "joint", "solid"):
        view._change(style=style)
        view._draw()
        assert not view.error
    view._toggle("grid", False)
    view._toggle("ao", True)
    view._toggle("shadows", False)
    view._change(camera="wrist")
    view._draw()
    assert not view.error
    assert np.allclose(view.renderer.projection.position, view.renderer.data.camera("wrist").xpos)
    view.resize(322, 221)
    qtbot.waitUntil(lambda: view.image.width() == 322)
    assert view.image.height() == 221


def test_scene_visibility_does_not_hide_imports_or_experiment_records(qtbot):
    from virtlab.desktop.experiments import _Replay
    from virtlab.desktop.import_dialog import ImportView

    host = Host()
    host.prefs["grid"] = True
    host.ui["hidden"] = ["robot", "FR_hip_joint"]
    go2 = RobotSession(builtin("go2"))
    for view in (
        ImportView(host),
        _Replay(host, first=True),
        Viewport(host, "scene"),
        Viewport(host, "debug"),
    ):
        qtbot.addWidget(view)
        try:
            if isinstance(view, ImportView):
                view.show_robot(go2)
            else:
                view.display(go2.model, go2.frame())
            view._draw()
            assert not view.error
            visible = view.renderer.segment_keys.values()
            if view.mode in ("scene", "debug"):
                assert "robot" not in visible and "FR_hip_joint" not in visible
            else:
                assert "robot" in visible and "FR_hip_joint" in visible
                assert view.renderer.pick(_point(view, "base_link"))[0] == "robot"
            assert host.ui["hidden"] == ["robot", "FR_hip_joint"]
        finally:
            view.dispose()


def test_mouse_teleop_only_when_recording_and_never_on_go2(show, panda, qtbot):
    view = show(panda, mode="debug")
    target = _point(view, "cube")
    _drag(view, target, target + QPoint(9, 7))
    assert not view.host.teleop and not view.host.edits
    view.host.recording = True
    _drag(view, target, target + QPoint(22, 4))
    assert len(view.host.teleop) >= 2
    assert all(t[2] == pytest.approx(panda.frame()["ee"][2]) for t in view.host.teleop)
    view.host.recording = False
    go2 = RobotSession(builtin("go2"))
    frame = go2.step(2.5)
    old = view.renderer
    view.display(go2.model, frame)
    assert old.gl is None
    qtbot.waitUntil(lambda: view.renderer.projection is not None)
    assert not view.error and not view.renderer.panda
    assert "FR_hip_joint" in view.renderer.segment_keys.values()
    assert view.renderer.pick(_point(view, "base_link"))[0] == "robot"
    view.dispose()
    assert view.renderer is None


@pytest.mark.parametrize("ortho", [False, True])
def test_depth_measurements_match_metric_surfaces(show, panda, ortho):
    view = show(panda)
    view._change(ortho=ortho, elevation=-89.99)
    view._draw()
    pixel = _point(view, "spare")
    key, hit = view.renderer.pick(pixel)
    assert key == "spare"
    centre = panda.data.body("spare").xpos
    half = panda.model.geom("spare").size
    assert hit[2] == pytest.approx(centre[2] + half[2], abs=0.00025)
    assert view.renderer.occluded(pixel, centre)
    assert not view.renderer.occluded(pixel, hit)


def test_debug_tools_adjust_camera_without_editing_recorded_data(show, panda):
    view = show(panda, mode="debug")
    initial = panda.snapshot()
    point = _point(view, "cube")
    for tool, field in (("move", "target"), ("rotate", "azimuth"), ("scale", "distance")):
        before = view.view[field]
        view.tool(tool)
        _drag(view, point, point + QPoint(15, -17))
        assert view.view[field] != before
    assert not view.host.edits
    assert not view.host.teleop
    assert initial == panda.snapshot()


def test_compact_controls_and_global_setting_changes(show, panda, qtbot):
    view = show(panda)
    view.resize(724, 526)
    qtbot.waitUntil(lambda: view.image.width() == 724)
    assert all(b.isVisible() for b in view.menus)
    assert view.menus[1].geometry().right() < _point(view, "link4").x() - 38
    view._toggle("shadows", False)
    assert not view._prefs()["shadows"]
    view.host.prefs["shadows"] = False
    assert not view._prefs()["shadows"]
    view.host.prefs["shadows"] = True
    assert view._prefs()["shadows"]


def test_editor_shadow_pass_never_changes_training_camera_or_geometry(show, panda):
    from virtlab.sensors import Camera

    original = panda.snapshot()
    materials = panda.model.mat_rgba.copy()
    lights = panda.model.light_diffuse.copy()
    frame = panda.frame()
    with Camera(panda.model, width=256, height=160) as camera:
        before = camera.capture(frame)
        view = show(panda)
        normal = view.image.copy()
        view._toggle("shadows", False)
        view._draw()
        assert not view.error and view.image != normal
        view.host.ui["hidden"] = ["table"]
        view._toggle("shadows", True)
        view._draw()
        assert not view.error and view.renderer.table is None
        view.host.ui["hidden"] = []
        view._change(camera="camera")
        view._draw()
        assert not view.error and view.renderer.table is None
        after = camera.capture(frame)
    np.testing.assert_array_equal(lights, panda.model.light_diffuse)
    np.testing.assert_array_equal(materials, panda.model.mat_rgba)
    assert original == panda.snapshot()
    np.testing.assert_array_equal(before["segmentation"], after["segmentation"])
    np.testing.assert_allclose(before["depth"], after["depth"], atol=0.0001)
    assert np.mean(np.abs(before["rgb"].astype(float) - after["rgb"])) < 0.1


def test_outline_does_not_wrap_across_viewport_edges(show, panda):
    renderer = show(panda).renderer
    renderer.ids = np.zeros((10, 12), np.uint32)
    renderer.ids[2:8, :3] = 300
    renderer.segment_keys = {1: "cube", 300: "bin"}
    pixels = np.zeros((10, 12, 3), np.uint8)
    renderer.outline(pixels, "bin", (255, 120, 10))
    assert pixels[3, 2, 0] == 255 and pixels[3, 3, 0] == 255
    assert not pixels[:, -1].any()


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_axis_drag_and_rotated_bin_preview_match_committed_geometry(show, axis):
    host = Host()
    host.scene["bin"]["rotation"] = [0.0, 0.0, -16.0]
    world = PandaWorld(scene=host.scene)
    view = show(world, host=host)
    start, end = view.handles[axis]
    point = (start + (end - start) * 0.85).toPoint()
    assert view._handle(point) == axis
    view.tool("move")
    _drag(view, point, point + ((end - start) * 0.26).toPoint())
    change = np.subtract(host.edits[-1][1]["position"], host.scene["bin"]["position"])
    assert change[axis] > 0 and np.count_nonzero(change) == 1
    view.tool("rotate")
    QTest.mousePress(view, Qt.LeftButton, pos=point)
    QTest.mouseMove(view, point + QPoint(14, -4))
    view._draw()
    assert not view.error
    rotation = view.preview[2]["rotation"]
    assert rotation[axis] == host.scene["bin"]["rotation"][axis] + 9.0
    updated = {**host.scene, "bin": {**host.scene["bin"], "rotation": rotation}}
    committed = PandaWorld(scene=updated)
    r = view.renderer
    for g in r.scene.geoms[: r.scene.ngeom]:
        if g.objid >= 0 and r.keys[g.objid] == "bin":
            np.testing.assert_allclose(g.pos, committed.data.geom_xpos[g.objid], atol=1e-6)
            np.testing.assert_allclose(g.mat.ravel(), committed.data.geom_xmat[g.objid], atol=1e-6)
    QTest.mouseRelease(view, Qt.LeftButton, pos=point + QPoint(14, -4))
    assert host.edits[-1] == ("bin", {"rotation": rotation})


def test_default_tabletop_framing_keeps_grasp_and_controls_clear(show):
    world = PandaWorld()
    view = show(world, mode="debug")
    for n in (0, 210):
        for _ in range(n - world.cycle):
            world.step(world.expert())
        view.display(world.model, world.frame())
        view._draw()
        assert not view.error
        r = view.renderer
        assert r.pick(_point(view, "cube"))[0] == "cube"
        segment = r.segments()

        def pixels(key):
            return np.where(np.isin(segment, [i for i, k in r.segment_keys.items() if key == k]))

        assert np.ptp(pixels("table")[1]) > view.width() * 0.88
        assert len(pixels("cube")[0]) > 560
        y, x = pixels("arm")
        assert y.min() > 5
        for widget in [view.strip, *view.menus]:
            box = widget.geometry()
            assert not np.any(
                (x >= box.left()) & (x <= box.right()) & (y >= box.top()) & (y <= box.bottom())
            )


@pytest.mark.integration
def test_experiment_default_and_reset_keep_both_real_outcomes_visible(qtbot, tmp_path):
    from virtlab.desktop.experiments import _Replay
    from virtlab.project import Project
    from virtlab.runs import Episode

    project = Project.create(tmp_path / "comparison")
    original = Episode(project, interval=0.2, place_offset=(0, -0.094))
    branch = Episode.branch(project, original.finish(), 3.8, offset=(0, 0.04))
    branch.finish()
    assert not original.world.score()["success"] and branch.world.score()["success"]
    host = Host()
    left, right = _Replay(host, first=True), _Replay(host, first=False)
    left.peer, right.peer = right, left
    try:
        for pane, run in ((left, original), (right, branch)):
            qtbot.addWidget(pane)
            pane.record, pane.world = {"frames": run.frames}, run.world
            pane.seek(8.2)
        assert left.view is right.view
        initial = left.view.copy()
        for when, width in ((8.2, 486), (4.2, 486), (8.2, 315)):
            for pane in (left, right):
                pane.resize(width, 440)
                pane.seek(when)
                pane._draw()
                assert not pane.error
                r = pane.renderer
                ids = r.segments()
                visible = [i for i, k in r.segment_keys.items() if k == "cube"]
                x = np.where(np.isin(ids, visible))[1]
                assert len(x) > 150 * (width / 486) ** 2
                assert 5 < x.min() and x.max() < width - 5
                assert r.pick(r.projection.point(pane.frame["cube"]))[0] == "cube"
                arm = [i for i, k in r.segment_keys.items() if k == "arm"]
                assert np.where(np.isin(ids, arm))[0].min() > 5
            right._change(azimuth=110)
            assert left.view["azimuth"] == 110
            left.reset_view()
            assert left.view is right.view and right.view == initial
    finally:
        left.dispose()
        right.dispose()
