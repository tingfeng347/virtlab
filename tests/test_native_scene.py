"""Check MuJoCo's compiled model, including the geometry IDs used by recordings."""

import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np
import pytest

from virtlab.physics import PandaWorld, default_scene
from virtlab.physics.model import BIN_FLOOR, BIN_WALL, _objects, compile_model
from virtlab.physics.scoring import location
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


def test_mixed_float32_and_json_fields_match_legacy_mjcf():
    # The stable strings come from the pre-migration NumPy compiler. A single
    # promoted mass or angle can change every frame after the next contact.
    scene = default_scene()
    scene["cube"].update(
        mass=np.float32(0.08),
        roughness=np.float32(0.65),
        friction=np.float32(0.6),
        rotation=np.array([3.1, 7.5, 30], dtype=np.float32),
        inertia=[0.000021, 0.000022, 0.000023],
    )
    scene["wide"] = {**scene["bin"], "mass": np.float32(0.42)}
    scene["bin"]["size"] = np.asarray(scene["bin"]["size"], dtype=np.float32)
    scene["table"]["roughness"] = np.array(0.32, dtype=np.float32)
    root = et.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    _objects(root, scene)
    cube = root.find(".//body[@name='cube']")
    assert cube.get("euler") == "0.05410520359874 0.1308996975422 0.5235987901688"
    assert cube.find("inertial").get("mass") == cube.find("geom").get("mass") == "0.08"
    assert cube.find("geom").get("friction") == "0.6000000238418579 0.004 0.0001"
    assert root.find(".//material[@name='vl_cube']").get("specular") == "0.23800002"
    assert root.find(".//material[@name='vl_table']").get("shininess") == "0.6499999761581"

    # The two bins have identical nominal sizes and total mass. Only the
    # container with a float32 size vector rounds its piece masses to float32.
    assert root.find(".//geom[@name='wide_floor']").get("mass") == "0.15436972502041918"
    assert root.find(".//geom[@name='bin_floor']").get("mass") == "0.15436973"
    assert root.find(".//geom[@name='bin_x1']").get("pos") == "0.1159999966621 0 0.004"
    assert root.find(".//geom[@name='bin_0_-1_lower']").get("size") == "0.0034 0.1169999986887"
    assert isinstance(scene["wide"]["mass"], np.float32)


@pytest.mark.parametrize("table_dtype", [float, np.float32, np.float64])
@pytest.mark.parametrize("cube_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("bin_dtype", [np.float32, np.float64])
def test_marker_heights_retain_each_numpy_addition_dtype(table_dtype, cube_dtype, bin_dtype):
    # With identical dimensions, a Python float and a NumPy float64 promote a
    # float32 size differently. The difference reaches IK at the release.
    scene = default_scene()
    table = scene["table"]
    table["position"][2] = table_dtype(-0.0167534)
    table["size"][2] = table_dtype(table["size"][2])
    for key, dtype in (("cube", cube_dtype), ("bin", bin_dtype)):
        scene[key]["size"] = np.asarray(scene[key]["size"], dtype=dtype)
    world = PandaWorld(scene, seed=5)
    top = table["position"][2] + table["size"][2] / 2
    assert world.pick[2] == float(top + world.half_cube[2])
    assert world.place[2] == float(top + BIN_FLOOR + world.half_cube[2])

    # Projecting the two markers uses centre heights. The target pose instead
    # uses the cube resting on the bin floor. Check both paths independently.
    camera = world.data.camera("overhead")
    noise = np.random.default_rng(5).normal(0, 0.23, size=(2, 2))
    focal = 480 / np.tan(np.radians(55) / 2)
    for i, (key, observed, half) in enumerate(
        (("cube", world.pick, world.half_cube), ("bin", world.place, world.half_bin))
    ):
        relative = world.data.body(key).xpos - camera.xpos
        pixels = np.rint(focal * relative[:2] / -relative[2]) + noise[i]
        expected = camera.xpos[:2] + pixels * (camera.xpos[2] - (top + half[2])) / focal
        np.testing.assert_allclose(observed[:2], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("size", [(0.24, 0.18, 0.10), (0.54, 0.56, 0.62)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bin_boundary_decisions_survive_checkpoint_restore(size, dtype):
    scene = default_scene()
    # Identical numeric dimensions, different source dtypes. A double table
    # height promotes the marker but must not promote the scoring thresholds.
    scene["table"]["size"][2] = np.float64(scene["table"]["size"][2])
    scene["bin"]["size"] = list(np.asarray(size, dtype=np.float32).astype(dtype))
    world = PandaWorld(scene, config={"gravity": 0.0})
    model, data = world.model, world.data
    # Isolate scoring from the solver moving a block that is touching a wall.
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    q = model.joint("cube_joint").qposadr[0]

    def thresholds(half):
        return [
            half[0] - BIN_WALL + 1e-5,
            half[1] - BIN_WALL + 1e-5,
            half[2] + 1e-5,
            -half[2] + BIN_FLOOR - 0.003,
        ]

    single = thresholds(world.half_bin.astype(np.float32))
    double = thresholds(world.half_bin.astype(np.float64))
    for axis, sign, edge32, edge64 in zip([0, 1, 2, 2], [1, 1, 1, -1], single, double, strict=True):
        edge = (float(edge32) + edge64) / 2
        expected = sign * edge < sign * (edge32 if dtype is np.float32 else edge64)
        data.qpos[q : q + 3] = data.body("bin").xpos
        data.qpos[q + axis] += edge - sign * world.half_cube[axis]
        data.qvel[:] = 0
        mj.mj_forward(model, data)
        assert location(data, world.half_cube, world.half_bin)[0] == expected
        checkpoint = world.snapshot()
        world.step(world.expert())
        assert world.score()["inside"] == expected
        world.restore(checkpoint)
        world.step(world.expert())
        assert world.score()["inside"] == expected


def test_array_scene_can_reset_and_replay_without_aliasing_the_source_buffers():
    scene = default_scene()
    size = np.asarray(scene["bin"]["size"], dtype=np.float32)
    position = np.asarray(scene["cube"]["position"], dtype=np.float32)
    offset = np.array([0, 0.05], dtype=np.float32)
    scene["bin"]["size"] = size
    scene["cube"]["position"] = position
    config = {"place_offset": offset}
    world = PandaWorld(scene, seed=5, config=config)
    model = world.model
    world.reset()
    assert world.model is model
    for _ in range(8):
        world.step(world.expert())
    saved = world.snapshot()
    expected = world.step_frame(world.expert())
    world.restore(saved)
    assert world.model is model
    assert world.step_frame(world.expert()) == expected

    # Changing either resettable position must not recompile the scene.
    position[1] = 0.02
    world.reset(scene=scene)
    assert world.model is model
    assert saved["scene"]["cube"]["position"][1] == 0
    world.restore(saved)
    assert world.step_frame(world.expert()) == expected
    size[0] = 0.31
    offset[1] = -0.04
    assert world.scene["bin"]["size"][0] == np.float32(0.24)
    assert world.config["place_offset"][1] == np.float32(0.05)
    saved["scene"]["bin"]["size"] = size.reshape(3, 1)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        world.restore(saved)
    assert world.frame() == expected


@pytest.mark.parametrize("vector", [np.asarray, list])
def test_equal_values_with_new_precision_recompile_on_reset_and_restore(vector):
    scene = default_scene()
    size = np.asarray(scene["bin"]["size"], dtype=np.float32)
    scene["bin"]["size"] = vector(size)
    world = PandaWorld(scene)
    saved = world.snapshot()
    original = world.model
    first_wall = original.geom("bin_x1").pos.copy()

    scene["bin"]["size"] = vector(size.astype(np.float64))
    world.reset(scene=scene)
    assert world.model is not original
    assert not np.array_equal(world.model.geom("bin_x1").pos, first_wall)
    world.restore(saved)
    assert world.half_bin.dtype == np.float32
    np.testing.assert_array_equal(world.model.geom("bin_x1").pos, first_wall)
