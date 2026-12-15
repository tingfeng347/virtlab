"""Compose a Panda MJCF and the editable, metric task scene."""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
import xml.etree.ElementTree as et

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
    et.SubElement(visual, "headlight", ambient="0.35 0.35 0.37", diffuse="0.28 0.28 0.29",
                  specular="0.06 0.06 0.06")
    et.SubElement(visual, "global", azimuth="104", elevation="-17", fovy="28",
                  offwidth="1600", offheight="1200")
    et.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    et.SubElement(visual, "map", znear="0.005", zfar="20", shadowscale="1.3", shadowclip="1.7")
    et.SubElement(visual, "rgba", haze="0.54 0.55 0.6 1")
    et.SubElement(root, "statistic", center="0.30 -0.04 0.21", extent="1.25")
    et.SubElement(assets, "texture", type="skybox", builtin="gradient", width="256", height="1536",
                  rgb1="0.37 0.39 0.45", rgb2="0.52 0.54 0.59")
    et.SubElement(assets, "texture", name="vl_grid", type="2d", builtin="checker", mark="edge",
                  rgb1="0.51 0.53 0.58", rgb2="0.51 0.53 0.58",
                  markrgb="0.78 0.81 0.84", width="256", height="256")
    et.SubElement(assets, "material", name="vl_floor", texture="vl_grid", texuniform="true",
                  texrepeat="2.5 2.5", specular="0.07")
    et.SubElement(assets, "texture", name="vl_holes", type="2d", file="vl_holes.png")
    et.SubElement(assets, "material", name="vl_alloy", rgba="0.52 0.55 0.59 1",
                  specular="0.6", shininess="0.4")
    et.SubElement(assets, "material", name="vl_graphite", rgba="0.16 0.17 0.19 1",
                  specular="0.7", shininess="0.3")
    et.SubElement(world, "geom", type="plane", size="0 0 0.05", name="floor",
                  pos="0 0 -0.80", material="vl_floor")
    et.SubElement(world, "light", pos="1 -1 2.3", dir="-0.32 0.36 -1", directional="true",
                  diffuse="0.43 0.42 0.41", specular="0.6 0.58 0.55")
    et.SubElement(world, "light", pos="-1 1 1.6", dir="0.25 -0.5 -1", directional="true",
                  diffuse="0.24 0.25 0.29", specular="0.43 0.47 0.5", castshadow="false")
    eye = (0.80, -1.93, 0.88)
    et.SubElement(world, "camera", name="viewport", pos=_vec(eye),
                  xyaxes=_eyes(eye, (0.29, -0.06, 0.20)), fovy="24")
    camera = scene["camera"]
    angles = camera["rotation"]
    orientation = ({"xyaxes": _eyes(camera["position"], (0.39, -0.06, 0.064))}
                   if not any(angles) else {"euler": _vec(np.radians(angles))})
    et.SubElement(world, "camera", name="camera", pos=_vec(camera["position"]),
                  fovy="52", **orientation)
    et.SubElement(world, "camera", name="overhead", pos="0.39 -0.06 0.9", fovy="55")
    et.SubElement(root.find(".//body[@name='hand']"), "camera", name="wrist",
                  pos="0.085 0 0.02", xyaxes="0 1 0 0.76 0 0.65", fovy="80")


def _geom(body, name, half, material, position=(0, 0, 0), *, visual=False, **options):
    if visual:
        options.update(contype="0", conaffinity="0", group="2", mass="0")
    return et.SubElement(body, "geom", name=name, type=options.pop("type", "box"),
                         pos=_vec(position), size=_vec(half), material=material, **options)


def _table(body, key, half, material, options):
    x, y, z = half
    _geom(body, key, half, material, **options)
    for i in (-1, 1):
        for j in (-1, 1):
            p = (i * (x - 0.04), j * (y - 0.04))
            tag = f"{key}_{i}_{j}"
            _geom(body, tag+"_leg", (0.025, 0.025, 0.38), "vl_alloy", (*p, -z-0.38), visual=True)
            _geom(body, tag+"_groove", (0.005, 0.026, 0.38), "vl_graphite", (*p, -z-0.38), visual=True)
            _geom(body, tag+"_bolt", (0.008, 0.001), "vl_graphite", (*p, z), visual=True, type="cylinder")
            _geom(body, tag+"_cap", (0.005, 0.001), "vl_alloy", (*p, z+0.0005), visual=True, type="cylinder")
        _geom(body, f"{key}_{i}_brace", (x-0.04, 0.022, 0.022), "vl_alloy",
              (0, i * (y-0.04), -z-0.044), visual=True)


def _bin(body, key, half, material, options):
    x, y, z = half
    w, bottom = BIN_WALL / 2, BIN_FLOOR / 2
    # Split the total specified mass by solid volume across the floor and walls.
    volume = x*y*bottom + (x*y - (x-2*w)*(y-2*w)) * (z-bottom)
    def piece(name, size, pos):
        props = {**options, "mass": str(float(options["mass"]) * math.prod(size) / volume)}
        _geom(body, key+"_"+name, size, material, pos, **props)
    piece("floor", (x, y, bottom), (0, 0, -z+bottom))
    for sign in (-1, 1):
        piece(f"x{sign}", (w, y, z-bottom), (sign * (x-w), 0, bottom))
        piece(f"y{sign}", (x-2*w, w, z-bottom), (0, sign * (y-w), bottom))
        _geom(body, f"{key}_rim_x{sign}", (w*1.36, y+0.002, 0.004), material,
              (sign * (x-w), 0, z-0.004), visual=True)
        _geom(body, f"{key}_rim_y{sign}", (x, w*1.36, 0.004), material,
              (0, sign * (y-w), z-0.004), visual=True)
        for side in (-1,1):
            _geom(body, f"{key}_rib{sign}_{side}", (0.002, 0.003, z-0.006), material,
                  (side*x*0.72, sign*y, -0.002), visual=True)


def _objects(root, scene):
    assets, world = root.find("asset"), root.find("worldbody")
    for key in sorted(scene):
        item = scene[key]
        if item["kind"] in ("robot", "camera"):
            continue
        position = item["position"]
        half = np.array(item["size"]) / 2
        material = "vl_"+key
        roughness = item["roughness"]
        color = et.SubElement(assets, "material", name=material, rgba=_color(item["color"]),
                              specular=str(0.68*(1-roughness)), shininess=str(0.7*(1-roughness)))
        body = et.SubElement(world, "body", pos=_vec(position), name=key,
                             euler=_vec(np.radians(item["rotation"])))
        if not item["fixed"]:
            et.SubElement(body, "freejoint", name=key+"_joint")
        if item.get("inertia"):
            et.SubElement(body, "inertial", pos="0 0 0", mass=str(item["mass"]),
                          diaginertia=_vec(item["inertia"]))
        options = dict(mass=str(item["mass"]), friction=f'{item["friction"]} 0.004 0.0001',
                       solref="0.006 1", solimp="0.96 0.995 0.001")
        if item["kind"] == "table":
            color.attrib.update(texture="vl_holes", texuniform="true", texrepeat="26 26")
            _table(body, key, half, material, options)
        elif item["kind"] == "bin":
            _bin(body, key, half, material, options)
        else:
            _geom(body, key, half, material, **options)


def compile_model(scene, model_path=PANDA):
    path = Path(model_path).resolve()
    xml = path.read_bytes()
    root = et.fromstring(xml)
    if root.find("include") is not None or root.find("extension") is not None:
        raise ValueError("Use the standalone Panda MJCF with local assets")
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("Expected Panda MJCF in radians")
    meshdir = (path.parent / compiler.get("meshdir", "")).resolve()
    if not meshdir.is_relative_to(path.parent):
        raise ValueError("Invalid mesh path")
    compiler.set("meshdir", str(meshdir))
    digest = hashlib.sha256(xml)
    for geom in root.iter():
        if "file" not in geom.attrib:
            continue
        resource = (meshdir / geom.get("file")).resolve()
        if geom.tag != "mesh" or not resource.is_relative_to(meshdir):
            raise ValueError("Expected local Panda mesh assets")
        digest.update(resource.read_bytes())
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
                pad.attrib.update(friction="1.4 0.004 0.0001", solref="0.004 1",
                                  solimp="0.96 0.995 0.001", condim="4")
    _studio(root, scene)
    _objects(root, scene)
    model = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"),
                                       assets={"vl_holes.png": _bench_tile()})
    return model, digest.hexdigest()
