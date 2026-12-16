"""Exercise native buffer boundaries without graphics or a desktop."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from virtlab import _sensors
from virtlab.sensors import replay


def test_incompatible_or_nonfinite_frame_does_not_partially_mutate_replay():
    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    data = mj.MjData(model)
    for bad in ({"qvel": [1, 2]}, {"qvel": [float("inf")]}, {"time": float("nan")}, {"ctrl": [0]}):
        with pytest.raises(ValueError):
            replay(model, data, {"time": 0.2, "qpos": [1], **bad})
        assert data.time == 0 and data.qpos[0] == 0
    replay(model, data, {"time": 0.2, "qpos": [1], "ctrl": []})
    assert data.qpos[0] == 1 and data.time == 0.2
    with pytest.raises(ValueError):
        replay(mj.MjModel.from_xml_string("<mujoco/>"), data, {"time": 0.0})


def test_segment_codes_use_all_three_bytes_without_aliasing_the_background():
    scene = SimpleNamespace(ngeom=65538, geoms=[SimpleNamespace(segid=65536, objid=11, objtype=5)])
    rgb = np.array([[[1, 0, 1]], [[0, 0, 0]]], np.uint8)
    result = _sensors.labels(rgb, scene, bottom_up=True)
    assert result.tolist() == [[[-1, -1]], [[11, 5]]]
    with pytest.raises(ValueError):
        _sensors.labels(np.full((1, 1, 3), 255, np.uint8), scene)


def test_camera_stamps_include_the_terminal_observation_only_once():
    for n in [1, 2, 50, 51, 501]:
        for stride in [1, 2, 7, 25, 50, 500, 2**80]:
            assert _sensors.sample_indices(n, stride) == [*range(0, n - 1, stride), n - 1]
    for times in [[], [float("nan")], [0, 1, 1], [2, 1]]:
        with pytest.raises(ValueError):
            _sensors.check_clock([{"time": t} for t in times])


@pytest.mark.parametrize("ortho", [True, False])
@pytest.mark.parametrize("reversed_z", [True, False])
def test_bottom_up_frustum_decode_is_bit_exact(ortho, reversed_z):
    raw = np.random.default_rng(3).random((90, 160), dtype=np.float32)
    near, far = 0.0048, 25.9
    camera = SimpleNamespace(frustum_near=near, frustum_far=far, orthographic=ortho)
    z = raw[::-1].astype(np.float64)
    if not reversed_z:
        z = 1.0 - z
    expected = far - z * (far - near) if ortho else (near * far) / (near + z * (far - near))
    actual = _sensors.depth(raw, camera, not reversed_z, bottom_up=True)
    np.testing.assert_array_equal(actual, expected.astype(np.float32))
