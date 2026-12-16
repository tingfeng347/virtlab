"""Composition and pointer clearance in the built-in tabletop observers."""

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint

from virtlab.desktop.common import theme
from virtlab.desktop.experiments import _Replay
from virtlab.desktop.viewport import Viewport
from virtlab.physics import PandaWorld, default_scene
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def host():
    prefs = {"theme": "dark", "resolution": 100, "msaa": 4}
    return SimpleNamespace(ui={}, prefs=prefs, colors=theme(prefs), t=lambda zh, en: zh)


@pytest.mark.parametrize("mode", ["scene", "debug"])
def test_front_edge_descends_to_the_right_as_in_the_tabletop_prototypes(qtbot, host, mode):
    world = PandaWorld()
    view = Viewport(host, mode)
    qtbot.addWidget(view)
    try:
        view.resize(977, 683)
        view.display(world.model, world.frame())
        view._draw()
        assert not view.error

        table = default_scene()["table"]
        x, y, z = table["position"]
        width, depth, height = table["size"]
        project = view.renderer.projection.point
        left = project((x - width / 2, y - depth / 2, z + height / 2))
        right = project((x + width / 2, y - depth / 2, z + height / 2))
        assert 0 < left.x() < right.x() < view.width()
        assert 0 < left.y() < right.y() < view.height()
    finally:
        view.dispose()


@pytest.mark.integration
def test_landed_cube_accepts_small_pointer_offsets_in_both_pane_sizes(qtbot, host, tmp_path):
    project = Project.create(tmp_path / "comparison")
    original = Episode(project, interval=0.2, place_offset=(0, -0.094)).finish()
    branch = Episode.branch(project, original, 3.8, offset=(0, 0.04))
    branch.finish()
    assert branch.world.score()["success"]

    pane = _Replay(host, first=False)
    qtbot.addWidget(pane)
    try:
        pane.record, pane.world = {"frames": branch.frames}, branch.world
        for width, radius in ((486, 2), (315, 1)):
            pane.resize(width, 440)
            pane.seek(8.2)
            pane._draw()
            assert not pane.error
            renderer = pane.renderer
            center = renderer.projection.point(pane.frame["cube"]).toPoint()
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    assert renderer.pick(center + QPoint(dx, dy))[0] == "cube"
    finally:
        pane.dispose()
