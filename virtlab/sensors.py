"""Offscreen cameras and time-aligned RGB, metric depth and geometry segmentation."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco as mj
import numpy as np
from PIL import Image

from .runs import make_world
from .storage import encode, export_path


def replay(model, data, frame):
    for key in ("qpos", "qvel", "ctrl"):
        if key in frame:
            dest = getattr(data, key)
            if len(frame[key]) != len(dest):
                raise ValueError("轨迹与机器人版本不兼容")
            dest[:] = frame[key]
    data.time = frame["time"]
    mj.mj_forward(model, data)


class Camera:
    def __init__(self, model, width=640, height=360):
        self.model = model
        self.data = mj.MjData(model)
        self.options = mj.MjvOption()
        self.options.geomgroup[3:] = 0
        self.renderer = mj.Renderer(model, height=height, width=width)

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def capture(self, frame, *, camera="camera", channels=("rgb", "depth", "segmentation")):
        replay(self.model, self.data, frame)
        r = self.renderer
        r.update_scene(self.data, camera=camera, scene_option=self.options)
        values = {}
        if "rgb" in channels:
            values["rgb"] = r.render()
        try:
            if "depth" in channels:
                r.enable_depth_rendering()
                values["depth"] = r.render()
                r.disable_depth_rendering()
            if "segmentation" in channels:
                r.enable_segmentation_rendering()
                values["segmentation"] = r.render()
        finally:
            r.disable_segmentation_rendering()
            r.disable_depth_rendering()
        return values

    def calibration(self, camera):
        cam = self.model.camera(camera)
        height, width = self.renderer.height, self.renderer.width
        f = float(0.5 * height / np.tan(np.deg2rad(cam.fovy[0]) / 2))
        return {
            "name": camera,
            "width": width,
            "height": height,
            "fx": f,
            "fy": f,
            "cx": (width - 1) / 2,
            "cy": (height - 1) / 2,
            "position": self.data.cam_xpos[cam.id].tolist(),
            "rotation": self.data.cam_xmat[cam.id].tolist(),
            "axes": "MuJoCo camera: +X right, +Y up, -Z forward",
        }


def colorize(model, samples):
    out = {}
    if "rgb" in samples:
        out["rgb"] = samples["rgb"]
    if "depth" in samples:
        depth = samples["depth"]
        # A fixed, monotone display curve per viewing range. The archive
        # always receives the original metric array, including distant pixels.
        if depth.min() > 1.0:
            gray = np.uint8(np.interp(depth, [1.36, 1.82, 2.2, 4, 25], [250, 191, 124, 61, 22]))
        else:
            gray = np.uint8(np.interp(depth, [0.04, 0.45, 1.1, 2], [250, 191, 67, 22]))
        out["depth"] = np.repeat(gray[..., None], 3, axis=2)
    if "segmentation" in samples:
        ids = samples["segmentation"][..., 0]
        palette = {
            "cube": (231, 161, 64),
            "spare": (210, 139, 57),
            "bin": (142, 122, 209),
            "table": (43, 69, 124),
            "world": (6, 8, 16),
        }
        lut = np.zeros((model.ngeom + 1, 3), np.uint8)
        for i, idx in enumerate(model.geom_bodyid):
            lut[i] = palette.get(model.body(idx).name, (59, 102, 194))
        out["segmentation"] = lut[np.where((ids < 0) | (ids >= model.ngeom), model.ngeom, ids)]
    return out


def segmentation_labels(model):
    """Geometry IDs are local to the compiled scene. Preserve the lookup per episode."""
    return [
        {
            "object_id": i,
            "object_type": int(mj.mjtObj.mjOBJ_GEOM),
            "geometry": model.geom(i).name or None,
            "body_id": int(body),
            "body": model.body(body).name or None,
        }
        for i, body in enumerate(model.geom_bodyid)
    ]


def export_dataset(project, rids, path, *, image_stride=0, width=640, height=360, camera="camera"):
    """Use separate arrays for lossless integer ID pairs and float32 depth, never colour maps."""
    from .archive import _check

    path = export_path(project, path)
    path.parent.mkdir(exist_ok=True, parents=True)
    manifest = {
        "format": "virtlab-dataset/1",
        "depth_unit": "m",
        "segmentation": ["object_id", "object_type"],
        "background": [-1, -1],
        "image_stride": image_stride,
        "episodes": [],
    }
    rids = list(rids)
    if not rids:
        raise ValueError("请先选择轨迹")
    if type(image_stride) is not int or image_stride < 0:
        raise ValueError("图像间隔必须为非负整数")
    with TemporaryDirectory(dir=path.parent) as temp:
        root = Path(temp)
        with ZipFile(root / "data.zip", "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for i, rid in enumerate(rids):
                row = project.run(rid)
                if row["kind"] != "demo":
                    raise PermissionError("只能导出示范轨迹")
                _check(row)
                prefix = f"episodes/{i:05d}"
                frames = row.pop("frames")
                row.pop("checkpoints")
                z.writestr(prefix + "/frames.json", encode(frames))
                meta = {**row, "count": len(frames), "path": prefix, "samples": []}
                manifest["episodes"].append(meta)
                if not image_stride:
                    continue
                d = row["definition"]
                world = make_world(project, d["state"], d["seed"])
                meta["segmentation_labels"] = segmentation_labels(world.model)
                with Camera(world.model, width, height) as sensor:
                    # Always include the observed terminal state, even for a
                    # short manual recording or a stride that misses it.
                    for k in [*range(0, len(frames) - 1, image_stride), len(frames) - 1]:
                        frame = frames[k]
                        sample = sensor.capture(frame, camera=camera)
                        result = {
                            "index": k,
                            "time": frame["time"],
                            "camera": sensor.calibration(camera),
                        }
                        for channel, array in sample.items():
                            ext = ".png" if channel == "rgb" else ".npy"
                            key = prefix + f"/{channel}/{k:06d}" + ext
                            if ext == ".png":
                                Image.fromarray(array).save(root / "frame.png")
                            else:
                                np.save(root / "frame.npy", array, allow_pickle=False)
                            z.write(root / ("frame" + ext), key)
                            result[channel] = key
                        meta["samples"].append(result)
            z.writestr("manifest.json", encode(manifest))
        (root / "data.zip").replace(path)
    return manifest


def read_dataset(path):
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["format"] != "virtlab-dataset/1":
            raise ValueError("Unknown dataset")
        files = set(z.namelist())
        for item in manifest["episodes"]:
            item["frames"] = json.loads(z.read(item["path"] + "/frames.json"))
            frames = item["frames"]
            if item["count"] != len(frames) or not frames:
                raise ValueError("Incomplete episode")
            for sample in item["samples"]:
                i = sample["index"]
                if type(i) is not int or not 0 <= i < len(frames) or sample["time"] != frames[i]["time"]:
                    raise ValueError("Sample and frame timestamps differ")
                for channel in ("rgb", "depth", "segmentation"):
                    if sample.get(channel) not in files:
                        raise ValueError(f"Missing {channel} sample")
    return manifest
