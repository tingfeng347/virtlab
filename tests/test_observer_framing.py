"""Composition and pointer clearance in the built-in tabletop observers."""

from types import SimpleNamespace

import pytest

from virtlab.desktop.common import theme
from virtlab.desktop.viewport import Viewport
from virtlab.physics import PandaWorld, default_scene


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
