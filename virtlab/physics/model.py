"""Compose a Panda MJCF and the editable, metric task scene."""

from __future__ import annotations

import io
import xml.etree.ElementTree as et
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .._project import command

PANDA = Path(__file__).resolve().parents[1] / "models" / "panda" / "panda.xml"
BIN_WALL = 0.008
BIN_FLOOR = 0.008


def _vec(values):
    return " ".join(f"{v:.13g}" for v in values)


def _eyes(position, target):
    z = np.subtract(position, target)
    if np.linalg.norm(z) < 1e-8:
        raise ValueError("Camera position coincides with its target")
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1, 0, 0])
    return _vec([*x, *np.cross(z, x)])


def _texture(gray):
    stream = io.BytesIO()
    pixels = Image.fromarray(gray.clip(0, 255).astype(np.uint8)).convert("RGB")
    pixels.save(stream, format="PNG", compress_level=1)
    return stream.getvalue()


@lru_cache(maxsize=1)
def _bench_tile():
    """Brushed aluminium with counterbored fixture holes, in local board UVs."""
    h, w = 768, 1152
    y, x = np.ogrid[:h, :w]
    u, v = x / w, y / h
    dx = (u * 29) % 1 - 0.5
    dy = (v * 20) % 1 - 0.5
    radius = np.hypot(dx, dy)
    rng = np.random.default_rng(46)
    gray = (
        234
        + 16 * np.cos(12 * u + 2 * v)
        + 7 * np.sin(3.7 * u + 3 * v)
        + 4 * np.cos(36 * u + 2 * v)
        + rng.normal(0, 5, (h, w))
        + rng.normal(0, 3.2, (h, 1))
    )
    gray = np.where(radius < 0.116, 168 + dy * 1300, gray)
    gray[radius < 0.083] = 18
    gray[radius < 0.063] = 5
    gray[:3, :] = gray[-3:, :] = 255
    gray[:, :3] = gray[:, -3:] = 255
    return _texture(gray)


@lru_cache(maxsize=1)
def _satin():
    """Subtle, moulded edge falloff around the lip and ribs of each wall."""
    y, x = np.ogrid[-1:1:192j, -1:1:384j]
    vertical = abs(y)
    horizontal = abs(x)
    grain = np.random.default_rng(188).normal(0, 2.0, (192, 384))
    falloff = 246 - 65 * vertical**10 - 39 * horizontal**8 + grain
    falloff -= 42 * np.exp(-(((horizontal - 0.72) / 0.045) ** 2))
    return _texture(falloff)


@lru_cache(maxsize=1)
def _block_finish():
    """Fine-grained microsurface and edge shading, shared by all painted boxes."""
    y, x = np.ogrid[-1:1:128j, -1:1:128j]
    grain = np.random.default_rng(129).normal(0, 2.2, (128, 128))
    gray = 226 - 13 * x + 14 * y - 37 * np.maximum(abs(x), abs(y)) ** 18 + grain
    gray[2:4, :] = gray[:, 2:4] = 252
    return _texture(gray)


def _studio(root, scene):
    assets = root.find("asset")
    world = root.find("worldbody")
    visual = et.SubElement(root, "visual")
    et.SubElement(
        visual,
        "headlight",
        ambient="0.30 0.30 0.31",
        diffuse="0.28 0.28 0.28",
        specular="0.06 0.06 0.06",
    )
    et.SubElement(
        visual, "global", azimuth="84", elevation="-13.43", fovy="31", offwidth="1600", offheight="1200"
    )
    et.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    et.SubElement(
        visual,
        "map",
        znear="0.005",
        zfar="20",
        shadowscale="1.22",
        shadowclip="1",
        fogstart="2.25",
        fogend="5.0",
    )
    et.SubElement(visual, "rgba", haze="0.49 0.50 0.54 1", fog="0.47 0.48 0.52 1")
    et.SubElement(root, "statistic", center="0.32 0 0.266", extent="1.25")
    et.SubElement(
        assets,
        "texture",
        type="skybox",
        builtin="gradient",
        width="256",
        height="1536",
        rgb1="0.37 0.39 0.45",
        rgb2="0.52 0.54 0.59",
    )
    et.SubElement(
        assets,
        "texture",
        name="vl_grid",
        type="2d",
        builtin="checker",
        mark="edge",
        rgb1="0.52 0.54 0.58",
        rgb2="0.52 0.54 0.58",
        markrgb="0.78 0.81 0.84",
        width="256",
        height="256",
    )
    et.SubElement(
        assets,
        "material",
        name="vl_floor",
        texture="vl_grid",
        texuniform="true",
        texrepeat="4 4",
        specular="0.07",
    )
    et.SubElement(assets, "texture", name="vl_holes", type="2d", file="vl_holes.png")
    et.SubElement(assets, "texture", name="vl_satin", type="2d", file="vl_satin.png")
    et.SubElement(assets, "texture", name="vl_finish", type="2d", file="vl_finish.png")
    et.SubElement(
        assets, "material", name="vl_bevel", rgba=".92 .92 .93 1", specular=".82", shininess=".36"
    )
    et.SubElement(
        assets, "material", name="vl_alloy", rgba="0.52 0.55 0.59 1", specular="0.6", shininess="0.4"
    )
    et.SubElement(
        assets,
        "material",
        name="vl_graphite",
        rgba="0.145 0.148 0.16 1",
        specular="0.7",
        shininess="0.3",
    )
    et.SubElement(
        world, "geom", type="plane", size="0 0 0.05", name="floor", pos="0 0 -0.80", material="vl_floor"
    )
    # One soft, nearly overhead key plus weaker opposing studio fill and rim.
    for pos, direction, power, glint, shadow in (
        ("0.4 -0.45 2.5", "-0.06 0.12 -1", ".12 .12 .12", ".4 .4 .4", "true"),
        ("-0.4 0.7 1.6", "0.3 -0.5 -0.8", ".22 .22 .235", ".50 .50 .57", "false"),
        ("1.2 -1.0 1.4", "-0.55 0.65 -0.6", ".20 .195 .19", ".48 .48 .47", "false"),
        ("-1 -0.6 1.3", "0.72 0.4 -0.42", ".16 .16 .16", ".46 .46 .46", "false"),
    ):
        et.SubElement(
            world,
            "light",
            pos=pos,
            dir=direction,
            directional="true",
            diffuse=power,
            specular=glint,
            castshadow=shadow,
        )
    eye = (0.14, -1.72, 0.68)
    et.SubElement(
        world, "camera", name="viewport", pos=_vec(eye), xyaxes=_eyes(eye, (0.32, 0, 0.266)), fovy="31"
    )
    camera = scene["camera"]
    angles = camera["rotation"]
    orientation = (
        {"xyaxes": _eyes(camera["position"], (0.40, -0.12, 0.058))}
        if not any(angles)
        else {"euler": _vec(np.radians(angles))}
    )
    et.SubElement(world, "camera", name="camera", pos=_vec(camera["position"]), fovy="47", **orientation)
    et.SubElement(world, "camera", name="overhead", pos="0.39 -0.06 0.9", fovy="55")
    et.SubElement(
        root.find(".//body[@name='hand']"),
        "camera",
        name="wrist",
        pos="0.085 0 0.02",
        xyaxes="0 1 0 0.76 0 0.65",
        fovy="80",
    )


def _finish(root):
    """Presentation-only base plate, encoder covers and gripper finish."""
    for name, rgba, spec, shininess in (
        ("white", "0.96 0.96 0.97 1", ".38", ".43"),
        ("off_white", ".84 .85 .87 1", ".33", ".48"),
        ("black", ".14 .15 .17 1", ".29", ".32"),
    ):
        mat = root.find(f"asset/material[@name='{name}']")
        if mat is not None:
            mat.attrib.update(rgba=rgba, specular=spec, shininess=shininess)
    for mesh in ("hand_0", "hand_3", "hand_4", "link7_7"):
        g = root.find(f".//geom[@mesh='{mesh}']")
        if g is not None:
            g.set("material", "black")
    for part, location, radius, rotation in (
        ("link1", (0, -0.096, 0), 0.050, "1 1 0 0"),
        ("link4", (0, 0, 0.093), 0.049, "1 0 0 0"),
    ):
        body = root.find(f".//body[@name='{part}']")
        if body is not None:
            _geom(
                body,
                part + "_cover",
                (radius, 0.016),
                "vl_graphite",
                location,
                type="cylinder",
                quat=rotation,
                visual=True,
            )
            cap = (0, -0.109, 0) if part == "link1" else (0, 0, 0.107)
            _geom(
                body,
                part + "_cap",
                (radius * 0.99, radius * 0.99, 0.023),
                "black",
                cap,
                type="ellipsoid",
                quat=rotation,
                visual=True,
            )
    hand = root.find(".//body[@name='hand']")
    for side in (-1, 1):
        for end in (-1, 1):
            _geom(
                hand,
                f"hand_stud_{side}_{end}",
                (0.0036, 0.0018),
                "vl_alloy",
                (0.018 * side, 0.074 * end, 0.031),
                visual=True,
                type="cylinder",
                quat="1 0 1 0",
            )
            _geom(
                hand,
                f"hand_socket_{side}_{end}",
                (0.0017, 0.0005),
                "vl_graphite",
                (0.020 * side, 0.074 * end, 0.031),
                visual=True,
                type="cylinder",
                quat="1 0 1 0",
            )
    base = root.find(".//body[@name='link0']")
    _geom(base, "plate", (0.114, 0.098, 0.006), "vl_graphite", (-0.04, 0, 0.006), visual=True)
    for x in (-0.137, 0.055):
        for y in (-0.084, 0.084):
            _geom(
                base,
                f"bolt{x}_{y}",
                (0.009, 0.005),
                "vl_alloy",
                (x, y, 0.016),
                visual=True,
                type="cylinder",
            )
            _geom(
                base,
                f"bolt_head{x}_{y}",
                (0.004, 0.001),
                "vl_graphite",
                (x, y, 0.021),
                visual=True,
                type="cylinder",
            )


def _geom(body, name, half, material, position=(0, 0, 0), *, visual=False, **options):
    if visual:
        options.update(contype="0", conaffinity="0", group="2", mass="0")
    return et.SubElement(
        body,
        "geom",
        name=name,
        type=options.pop("type", "box"),
        pos=_vec(position),
        size=_vec(half),
        material=material,
        **options,
    )


def _bead(body, name, centre, axis, radius, length, material):
    """A smooth rolled edge, with its long axis along local X, Y or Z."""
    quat = ("1 0 1 0", "1 1 0 0", "1 0 0 0")[axis]
    _geom(body, name, (radius, length), material, centre, visual=True, type="capsule", quat=quat)


def _table_trim(body, key, half):
    x, y, z = half
    if min(x, y) <= 0.04 or z < 0.0015:
        return  # No space for the frame and chamfer on a miniature worktop.
    for i in (-1, 1):
        _bead(body, f"{key}_{i}_top_y", (0, i * y, z - 0.001), 0, 0.0015, x - 0.001, "vl_bevel")
        _bead(body, f"{key}_{i}_top_x", (i * x, 0, z - 0.001), 1, 0.0015, y - 0.001, "vl_bevel")
        _geom(
            body,
            f"{key}_{i}_track",
            (x - 0.04, 0.003, 0.005),
            "vl_graphite",
            (0, i * (y - 0.017), -z - 0.046),
            visual=True,
        )
        for j in (-1, 1):
            p = (i * (x - 0.04), j * (y - 0.04))
            tag = f"{key}_{i}_{j}"
            _geom(body, tag + "_leg", (0.025, 0.025, 0.38), "vl_alloy", (*p, -z - 0.38), visual=True)
            _geom(
                body, tag + "_flange", (0.026, 0.006, 0.38), "vl_graphite", (*p, -z - 0.38), visual=True
            )
            _geom(
                body, tag + "_groove", (0.005, 0.026, 0.38), "vl_graphite", (*p, -z - 0.38), visual=True
            )
            _geom(
                body, tag + "_bolt", (0.008, 0.001), "vl_graphite", (*p, z), visual=True, type="cylinder"
            )
            _geom(
                body,
                tag + "_cap",
                (0.005, 0.001),
                "vl_alloy",
                (*p, z + 0.0005),
                visual=True,
                type="cylinder",
            )
        _geom(
            body,
            f"{key}_{i}_brace",
            (x - 0.04, 0.022, 0.022),
            "vl_alloy",
            (0, i * (y - 0.04), -z - 0.044),
            visual=True,
        )


def _rim(body, key, half, material, sign):
    x, y, z = half
    for axis, length, offset in ((0, x, y), (1, y, x)):
        tag = f"{key}_{axis}_{sign}"
        loc = [0.0, 0.0, z - 0.0045]
        loc[1 - axis] = sign * (offset - 0.0014)
        _bead(body, tag + "_rim", loc, axis, 0.0054, length - 0.003, material + "_edge")
        loc[2] = z - 0.010
        _bead(body, tag + "_recess", loc, axis, 0.0027, length - 0.003, material + "_recess")
        loc[2] = -z + 0.0035
        _bead(body, tag + "_lower", loc, axis, 0.0034, length - 0.003, material + "_rib")
        for side in (-1, 1):
            loc[axis] = side * length * 0.72
            loc[1 - axis] = sign * offset
            loc[2] = -0.003
            _bead(body, f"{tag}_rib_{side}", loc, 2, 0.0034, z - 0.009, material + "_rib")


def _decimal(value, single):
    return str(np.float32(value) if single else value)


def _materials(assets, surfaces, kind, single):
    main, *accents = surfaces

    def decimal(value):
        return f"{value:.13g}" if kind == "table" else _decimal(value, single)

    et.SubElement(
        assets,
        "material",
        name=main["name"],
        rgba=_vec(main["rgba"]),
        specular=decimal(main["specular"]),
        shininess=decimal(main["shininess"]),
        texture=main["texture"],
        texuniform="false",
        texrepeat="1 1",
    )
    for accent in accents:
        et.SubElement(
            assets,
            "material",
            name=accent["name"],
            rgba=_vec(accent["rgba"]),
            specular=str(accent["specular"]).lstrip("0"),
        )
    return main["name"]


def _native_value(value):
    # Direct simulation clients may use NumPy rather than JSON vectors.
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (np.ndarray, np.integer, np.bool_)):
        return value.tolist()
    raise TypeError(f"Expected numeric scene values, got {type(value).__name__}")


def _scene_inputs(scene):
    # JSON alone loses NumPy scalar promotion and shortest decimal formatting.
    # Each editable field can arrive from a different tensor or Python list.
    inputs = dict(scene)
    precision = {}
    for key, item in scene.items():
        if item.get("kind") in ("camera", "robot"):
            continue
        fields = {
            field: True
            for field in ("size", "rotation", "roughness", "mass")
            if np.asarray(item.get(field)).dtype.type is np.float32
        }
        if fields:
            precision[key] = fields
        if "mass" in fields:
            # The original MJCF used the printed mass before splitting a bin.
            inputs[key] = {**item, "mass": float(str(item["mass"]))}
    return inputs, precision


def _objects(root, scene):
    """Serialize the native rigid bodies and interleave non-contact visual trim."""
    assets, world = root.find("asset"), root.find("worldbody")
    inputs, precision = _scene_inputs(scene)
    objects = command(
        "scene_model",
        scene=inputs,
        wall=BIN_WALL,
        floor=BIN_FLOOR,
        float32=precision,
        default=_native_value,
    )
    for item in objects:
        key, half = item["name"], item["half"]
        single = precision.get(key, {})
        if "size" in single:
            half = np.asarray(half, dtype=np.float32)
        material = _materials(assets, item["materials"], item["kind"], "roughness" in single)
        body = et.SubElement(
            world, "body", pos=_vec(item["position"]), name=key, euler=_vec(item["angles"])
        )
        if item["joint"]:
            et.SubElement(body, "freejoint", name=item["joint"])
        if item["inertia"]:
            et.SubElement(
                body,
                "inertial",
                pos="0 0 0",
                mass=_decimal(item["mass"], "mass" in single),
                diaginertia=_vec(item["inertia"]),
            )
        # For a bin, each mass is an arithmetic result in the size vector's dtype.
        mass_field = "size" if item["kind"] == "bin" else "mass"
        for part in item["boxes"]:
            _geom(
                body,
                part["name"],
                part["half"],
                material,
                part["offset"],
                mass=_decimal(part["mass"], mass_field in single),
                friction=" ".join(map(str, item["friction"])),
                solref=_vec(item["solref"]),
                solimp=_vec(item["solimp"]),
            )
            if "rim" in part:
                _rim(body, key, half, material, part["rim"])
        if item["kind"] == "table":
            _table_trim(body, key, half)


def compile_model(scene, model_path=PANDA):
    # Resolve local includes once, through the same closed VFS as the importer.
    # Delay this import: robot sessions also make use of physics.native.Runtime.
    from ..robots._assets import Source

    source = Source.read(model_path)
    root = source.root
    compiler = root.find("compiler")
    if source.format != "MJCF" or compiler is None or compiler.get("angle") != "radian":
        raise ValueError("Expected Panda MJCF in radians")
    keyframe = root.find("keyframe")
    if keyframe is not None:
        root.remove(keyframe)
    option = root.find("option")
    if option is None:
        option = et.SubElement(root, "option")
    option.attrib.update(integrator="implicitfast", cone="elliptic", impratio="10")
    base = root.find(".//body[@name='link0']")
    hand = root.find(".//body[@name='hand']")
    if base is None or hand is None:
        raise ValueError("Missing Panda base or gripper")
    base.set("pos", _vec(scene["panda"]["position"]))
    base.set("euler", _vec(np.radians(scene["panda"]["rotation"])))
    et.SubElement(hand, "site", name="tcp", pos="0 0 0.103", size="0.001", rgba="0 0 0 0")
    for finger in ("left_finger", "right_finger"):
        for pad in root.findall(f".//body[@name='{finger}']/geom"):
            if "pad" in pad.get("class", ""):
                pad.attrib.update(
                    friction="1.4 0.004 0.0001", solref="0.004 1", solimp="0.96 0.995 0.001", condim="4"
                )
    _studio(root, scene)
    _finish(root)
    _objects(root, scene)
    model = mj.MjModel.from_xml_string(
        et.tostring(root, encoding="unicode"),
        assets={
            **source.vfs,
            "vl_holes.png": _bench_tile(),
            "vl_satin.png": _satin(),
            "vl_finish.png": _block_finish(),
        },
    )
    return model, source.digest
