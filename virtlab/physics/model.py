"""Compose a Panda MJCF and the editable, metric task scene."""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as et
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

PANDA = Path(__file__).resolve().parents[1] / "models" / "panda" / "panda.xml"
BIN_WALL = 0.008
BIN_FLOOR = 0.008


def _vec(values):
    return " ".join(f"{v:.13g}" for v in values)


def _color(text):
    return _vec([*(c / 255.0 for c in bytes.fromhex(text.lstrip("#"))), 1.0])


def _eyes(position, target):
    z = np.subtract(position, target)
    if np.linalg.norm(z) < 1e-8:
        raise ValueError("Camera position coincides with its target")
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1, 0, 0])
    return _vec([*x, *np.cross(z, x)])


def _bench_tile():
    """One repeat of the tapped aluminium breadboard surface, generated offline."""
    y, x = np.mgrid[-64:64, -64:64]
    r = np.hypot(x, y)
    rng = np.random.default_rng(46)
    gray = 243.0 + rng.normal(0, 2.5, x.shape) + rng.normal(0, 3, (128, 1))
    gray[r < 11] = np.clip(115 + y[r < 11] * 14, 45, 252)
    gray[r < 8] = 45
    gray[r < 6] = 22
    stream = io.BytesIO()
    Image.fromarray(gray.clip(0, 255).astype(np.uint8)).convert("RGB").save(stream, format="PNG")
    return stream.getvalue()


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


def _table(body, key, half, material, options):
    x, y, z = half
    _geom(body, key, half, material, **options)
    for i in (-1, 1):
        for j in (-1, 1):
            p = (i * (x - 0.04), j * (y - 0.04))
            tag = f"{key}_{i}_{j}"
            _geom(body, tag + "_leg", (0.025, 0.025, 0.38), "vl_alloy", (*p, -z - 0.38), visual=True)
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


def _bin(body, key, half, material, options):
    x, y, z = half
    w, bottom = BIN_WALL / 2, BIN_FLOOR / 2
    # Split the total specified mass by solid volume across the floor and walls.
    volume = x * y * bottom + (x * y - (x - 2 * w) * (y - 2 * w)) * (z - bottom)

    def piece(name, size, pos):
        props = {**options, "mass": str(float(options["mass"]) * math.prod(size) / volume)}
        _geom(body, key + "_" + name, size, material, pos, **props)

    piece("floor", (x, y, bottom), (0, 0, -z + bottom))
    for sign in (-1, 1):
        piece(f"x{sign}", (w, y, z - bottom), (sign * (x - w), 0, bottom))
        piece(f"y{sign}", (x - 2 * w, w, z - bottom), (0, sign * (y - w), bottom))
        _geom(
            body,
            f"{key}_rim_x{sign}",
            (w * 1.36, y + 0.002, 0.004),
            material + "_edge",
            (sign * (x - w), 0, z - 0.004),
            visual=True,
        )
        _geom(
            body,
            f"{key}_rim_y{sign}",
            (x, w * 1.36, 0.004),
            material + "_edge",
            (0, sign * (y - w), z - 0.004),
            visual=True,
        )
        for side in (-1, 1):
            _geom(
                body,
                f"{key}_rib{sign}_{side}",
                (0.002, 0.003, z - 0.006),
                material + "_rib",
                (side * x * 0.72, sign * y, -0.002),
                visual=True,
            )


def _objects(root, scene):
    assets, world = root.find("asset"), root.find("worldbody")
    for key in sorted(scene):
        item = scene[key]
        if item["kind"] in ("robot", "camera"):
            continue
        position = item["position"]
        half = np.array(item["size"]) / 2
        material = "vl_" + key
        roughness = item["roughness"]
        color = et.SubElement(
            assets,
            "material",
            name=material,
            rgba=_color(item["color"]),
            specular=str(0.68 * (1 - roughness)),
            shininess=str(0.7 * (1 - roughness)),
        )
        body = et.SubElement(
            world, "body", pos=_vec(position), name=key, euler=_vec(np.radians(item["rotation"]))
        )
        if not item["fixed"]:
            et.SubElement(body, "freejoint", name=key + "_joint")
        if item.get("inertia"):
            et.SubElement(
                body, "inertial", pos="0 0 0", mass=str(item["mass"]), diaginertia=_vec(item["inertia"])
            )
        options = dict(
            mass=str(item["mass"]),
            friction=f"{item['friction']} 0.004 0.0001",
            solref="0.006 1",
            solimp="0.96 0.995 0.001",
        )
        if item["kind"] == "table":
            color.attrib.update(
                shininess="0.65",
                specular="0.13",
                texture="vl_holes",
                texuniform="true",
                texrepeat="58 58",
            )
            _table(body, key, half, material, options)
        elif item["kind"] == "bin":
            rgb = np.frombuffer(bytes.fromhex(item["color"][1:]), dtype=np.uint8) / 255
            for name, factor in (("_edge", 1.24), ("_rib", 1.11)):
                et.SubElement(
                    assets,
                    "material",
                    name=material + name,
                    rgba=_vec([*np.minimum(rgb * factor, 1.0), 1.0]),
                    specular=".52",
                )
            _bin(body, key, half, material, options)
        else:
            _geom(body, key, half, material, **options)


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
        et.tostring(root, encoding="unicode"), assets={**source.vfs, "vl_holes.png": _bench_tile()}
    )
    return model, source.digest
