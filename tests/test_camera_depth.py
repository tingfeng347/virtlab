"""Independent geometric checks for metric depth and RGB / object ID alignment."""

import mujoco as mj
import numpy as np
import pytest

from virtlab.physics import PandaWorld
from virtlab.sensors import Camera


@pytest.mark.parametrize("orthographic", [False, True])
def test_metric_depth_has_correct_clipping_orientation_and_object_ids(orthographic):
    # Place coloured patches at known pixel centres in a deliberately asymmetric
    # layout. A vertical flip or using ray length instead of optical-axis depth
    # makes the red (upper left) and blue (lower right) samples fail.
    width, height = 241, 181
    patches = [
        (45, 24, 0.18, "1 0 0"),
        (120, 90, 1.5, "0 1 0"),
        (185, 152, 3.0, "0 0 1"),
        (185, 34, 0.0064, "1 1 0"),
        (55, 145, 24.98, "0 1 1"),
    ]
    projection = 'projection="orthographic" fovy="2"' if orthographic else 'fovy="60"'
    surfaces = []
    for u, v, distance, color in patches:
        scale = 2 / height if orthographic else 2 * distance * np.tan(np.pi / 6) / height
        x = (u - 120) * scale
        y = (90 - v) * scale
        half = 5 * scale
        surfaces.append(
            f'<geom type="box" pos="{x} {y} {-distance - 0.00001}" '
            f'size="{half} {half} 0.00001" rgba="{color} 1"/>'
        )
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <statistic extent="1.25"/>
      <visual>
        <map znear="0.005" zfar="20"/>
        <quality offsamples="0"/>
        <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
      </visual>
      <worldbody>
        <camera name="camera" {projection}/>
        {"".join(surfaces)}
        <geom type="box" size="4 4 0.0001" pos="0 0 -0.005"/>
        <geom type="box" size="40 40 0.001" pos="0 0 -26"/>
      </worldbody>
    </mujoco>""")
    with Camera(model, width, height) as sensor:
        frame = {"time": 0.0}
        sample = sensor.capture(frame)
        z, ids = sample["depth"], sample["segmentation"]
        assert z.shape == (height, width) and z.dtype == np.float32
        assert np.isfinite(z).all() and z.min() >= 0.006249 and z.max() <= 25.0
        for i, (u, v, distance, color) in enumerate(patches):
            assert tuple(ids[v, u]) == (i, mj.mjtObj.mjOBJ_GEOM)
            np.testing.assert_array_equal(sample["rgb"][v, u] > 100, np.fromstring(color, sep=" ") > 0)
            # Bound perspective quantisation near the far plane separately.
            assert z[v, u] == pytest.approx(distance, abs=max(4e-6, 2.5e-5 * distance**2))
        background = ids[..., 0] == -1
        assert background[0, 0] and background[-1, -1]
        assert np.all(ids[background] == -1)
        assert np.all(z[background] == 25.0)
        for channel in sample:
            separate = sensor.capture(frame, camera=0, channels=[channel])
            assert list(separate) == [channel]
            np.testing.assert_array_equal(separate[channel], sample[channel])

        # Exercise both depth conventions on every host without asking a GL
        # driver for a mapping that it cannot support natively.
        near, far = 0.00625, 25.0
        mid = (near + far) / 2 if orthographic else 2 / (1 / near + 1 / far)
        raw = np.array([0.0, 0.5, 1.0], np.float32)
        sensor.context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZERONEAR
        np.testing.assert_allclose(sensor._depth(raw), [near, mid, far], rtol=1e-6)
        sensor.context.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
        np.testing.assert_allclose(sensor._depth(raw), [far, mid, near], rtol=1e-6)


def test_panda_depth_matches_calibrated_world_rays_during_grasp():
    world = PandaWorld()
    for _ in range(210):
        world.step(world.expert())
    model = world.model
    frame = world.frame()
    with Camera(model, 640, 360) as sensor:
        for name in ("camera", "overhead", "wrist"):
            sample = sensor.capture(frame, camera=name)
            cal = sensor.calibration(name)
            origin = np.asarray(cal["position"])
            rotation = np.asarray(cal["rotation"]).reshape(3, 3)
            # The raised arm hides the cube from directly overhead.
            surfaces = ("table", "bin_floor") if name == "overhead" else ("table", "cube")
            for surface in surfaces:
                target = model.geom(surface).id
                mask = sample["segmentation"][..., 0] == target
                # Ignore mixed edge pixels from the multisampled framebuffer.
                inner = mask.copy()
                for axis in (0, 1):
                    inner &= np.roll(mask, 2, axis) & np.roll(mask, -2, axis)
                y, x = np.nonzero(inner)
                assert len(y) >= 20
                hit = np.empty(1, np.int32)
                for i in np.linspace(0, len(y) - 1, 20, dtype=int):
                    u, v = x[i], y[i]
                    ray = rotation @ [(u - cal["cx"]) / cal["fx"], (cal["cy"] - v) / cal["fy"], -1]
                    # mj_ray solves origin + distance*ray against actual geoms.
                    distance = mj.mj_ray(
                        model, sensor.data, origin, ray, sensor.options.geomgroup, True, -1, hit
                    )
                    assert hit[0] == target
                    assert sample["depth"][v, u] == pytest.approx(distance, abs=5e-5)
