"""The tabletop studio lights affect the solid observer pass alone."""

import mujoco as mj
import numpy as np
import pytest

from virtlab.desktop._view_render import ViewRenderer, default_view
from virtlab.physics import PandaWorld
from virtlab.sensors import Camera


@pytest.mark.parametrize("msaa", [0, 4])
def test_studio_background_and_finish_preserve_the_bench_and_sensor(msaa):
    world = PandaWorld()
    model, frame = world.model, world.frame()
    prefs = {"theme": "light", "msaa": msaa}
    fog = model.vis.rgba.fog.copy()
    limits = (model.vis.map.fogstart, model.vis.map.fogend)
    samples = model.vis.quality.offsamples
    size = (976, 653)

    with Camera(model, 256, 160) as sensor:
        before = sensor.capture(frame, camera="wrist")
        renderer = ViewRenderer(model, prefs, tabletop=True)
        try:
            renderer.update(frame)
            view = default_view(model, world.data, tabletop=True)
            # Compare steady-state passes after the first GL depth buffer resolve.
            renderer.draw(size, view, prefs, [])
            light = renderer.draw(size, view, prefs, [])
            ids = renderer.segments().copy()
            depth = renderer.depth.copy()
            # Clear sky and perforated tabletop patches in the scene prototype.
            sky = light[80:190, 730:855].mean(axis=(0, 1))
            top = light[520:584, 417:550].astype(float)
            assert 126 < sky.mean() < 165 and np.ptp(sky) < 23
            assert 180 < top.mean() < 225
            assert top.std() > 10
            dark = renderer.draw(size, view, {**prefs, "theme": "dark"}, [])
            assert np.mean(np.abs(light.astype(float) - dark)) < 0.1
            np.testing.assert_array_equal(ids, renderer.segments())
            np.testing.assert_allclose(depth, renderer.depth, atol=1e-4)

            for change in ({"distance": 8.0}, {"camera": "wrist"}, {"style": "collision"}):
                renderer.draw(size, {**view, **change}, prefs, [])
                assert not renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG]
        finally:
            renderer.close()

        np.testing.assert_array_equal(model.vis.rgba.fog, fog)
        assert limits == (model.vis.map.fogstart, model.vis.map.fogend)
        assert samples == model.vis.quality.offsamples
        after = sensor.capture(frame, camera="wrist")
        np.testing.assert_array_equal(before["segmentation"], after["segmentation"])
        np.testing.assert_allclose(before["depth"], after["depth"], atol=1e-4)
        assert np.mean(np.abs(before["rgb"].astype(float) - after["rgb"])) < 0.1
