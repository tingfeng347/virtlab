"""Check MuJoCo's compiled model, including the geometry IDs used by recordings."""

import numpy as np
import pytest

from virtlab.physics import default_scene
from virtlab.physics.model import BIN_FLOOR, BIN_WALL, compile_model
from virtlab.project import validate


def test_movable_container_has_the_inertia_of_a_hollow_solid():
    scene = default_scene()
    size = np.array([0.27, 0.185, 0.102])
    mass = 0.72
    friction = 0.6123456789012782
    scene["bin"].update(
        fixed=False, size=size.tolist(), mass=mass, rotation=[20, 13, 74], friction=friction
    )
    model, _ = compile_model(scene)
    body = model.body("bin")
    assert body.mass[0] == pytest.approx(mass)
    assert model.joint("bin_joint").bodyid[0] == body.id

    # Independent check by subtracting the cavity from a full block. Offset
    # both moments to the resulting centre of mass with the parallel axis rule.
    cavity = size - [2 * BIN_WALL, 2 * BIN_WALL, BIN_FLOOR]
    outer, inner = np.prod(size), np.prod(cavity)
    centre = -inner * BIN_FLOOR / 2 / (outer - inner)
    np.testing.assert_allclose(body.ipos, [0, 0, centre], atol=1e-15)

    def moments(dims, z):
        return (np.sum(dims**2) - dims**2) / 12 + np.array([z**2, z**2, 0])

    expected = outer * moments(size, centre) - inner * moments(cavity, BIN_FLOOR / 2 - centre)
    expected *= mass / (outer - inner)
    np.testing.assert_allclose(np.sort(body.inertia), np.sort(expected), rtol=1e-12)

    # Ten non-contact trim pieces follow each wall pair. Segment labels use
    # the actual MuJoCo IDs, so even reordering those visuals breaks replay.
    start = model.geom("bin_floor").id
    for offset, name in zip([0, 1, 2, 13, 14], ["floor", "x-1", "y-1", "x1", "y1"], strict=True):
        part = model.geom("bin_" + name)
        assert part.id == start + offset and part.contype[0]
        assert part.friction[0] == friction


def test_direct_scene_accepts_numpy_and_omits_editor_metadata():
    scene = default_scene()
    scene["cube"].update(
        size=np.array([0.03, 0.04, 0.05]), rotation=[np.int64(12), np.int32(34), 56], inertia=None
    )
    scene["cube"].pop("name")
    scene["夹具"] = {**scene["spare"], "position": [0.15, 0.14, 0.02]}
    scene["table"].update(size=[0.6, 0.7, 2e-5], mass=0)
    for name in ("camera", "panda"):
        scene[name] = {key: scene[name][key] for key in ("kind", "position", "rotation")}

    model, _ = compile_model(scene)
    np.testing.assert_array_equal(model.geom("cube").size, [0.015, 0.02, 0.025])
    assert model.body("夹具").mass[0] == scene["spare"]["mass"]
    # A simulation-only input must not loosen the editor's revision rules.
    assert validate({"table": scene["table"]})
    assert validate({"夹具": scene["夹具"]})


def test_compilation_is_independent_of_dictionary_order():
    scene = default_scene()
    scene["spare"].update(rotation=[12, -31, 111], inertia=[0.000021, 0.000022, 0.000023])
    reference, _ = compile_model(scene)
    reordered, _ = compile_model(dict(reversed(scene.items())))
    assert reference.names == reordered.names
    for field in ("qpos0", "body_inertia", "geom_matid", "geom_pos", "mat_rgba", "mat_specular"):
        np.testing.assert_array_equal(getattr(reference, field), getattr(reordered, field))
