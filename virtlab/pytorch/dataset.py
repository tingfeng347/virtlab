"""Map-style PyTorch access to VirtLab demonstrations, with no simulator in the workers."""

from __future__ import annotations

import json
import operator
from contextlib import closing
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from ..project import Project

_REQUIRED = ("time", "pick", "place")
_MAX_FLOAT = float(np.finfo(np.float32).max)
_CHANNELS = ("rgb", "depth", "segmentation")
_MAX_JSON_BYTES = 256 * 1024**2
_MAX_PIXELS = 4096**2


def _authorise(state):
    from ..learning.episodes import observations

    protocol = state.get("protocol", {})
    if not isinstance(protocol.get("observations"), list):
        raise PermissionError("Missing demonstration observation permissions")
    observations(protocol, _REQUIRED)


def _training_only(item):
    if (
        item.get("kind") not in (None, "demo")
        or item.get("purpose") not in (None, "demo", "train", "training")
        or item.get("split") not in (None, "train")
    ):
        raise PermissionError("Only training demonstrations are allowed")


def _demo(row):
    if row.get("kind") != "demo" or not row["id"].startswith("EP_") or not row["id"][3:].isdecimal():
        raise PermissionError("Only demonstration episodes are allowed")
    _training_only(row)
    _training_only(row["definition"])
    _authorise(row["definition"].get("state", {}))


def _number(value):
    return type(value) in (int, float) and -_MAX_FLOAT <= value <= _MAX_FLOAT


def _vector(values, length, key):
    if not isinstance(values, list) or len(values) != length or not all(map(_number, values)):
        raise ValueError(f"Expected {length} finite values in {key}")
    return values


def _actions(frames):
    """Pair the *outgoing* action with authorised input at that control boundary."""
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("Expected at least one action and its terminal observation")
    for i, frame in enumerate(frames):
        _training_only(frame)
        obs = frame.get("obs", {})
        if not all(key in obs for key in _REQUIRED):
            raise PermissionError("Missing authorised observation in demonstration frame")
        time = frame.get("time")
        if not _number(time) or not _number(obs["time"]) or time != obs["time"]:
            raise ValueError("Observation and frame timestamps differ")
        pick = _vector(obs["pick"], 3, "pick")
        place = _vector(obs["place"], 3, "place")
        action, effective = frame.get("action"), frame.get("effective")
        if i == len(frames) - 1:
            if action is not None or effective is not None:
                raise ValueError("Terminal frame must not have an outgoing action")
            break
        if not _number(effective) or effective <= time or effective != frames[i + 1]["time"]:
            raise ValueError("Action effective time must equal the next strictly increasing timestamp")
        command = _vector(action, 4, "action")
        if not -1e-8 <= command[3] <= 0.0800001:
            raise ValueError("Gripper gap must be in metres in [0, 0.08]")
        yield i, float(time), float(effective), [time, *pick, *place, *command]


def _project_rows(project, ids):
    from ..jobs import selected_demos
    from ..project import Project

    if not isinstance(project, Project):
        raise TypeError("Expected a VirtLab Project or an exported dataset ZIP path")
    _authorise(project.state())
    if ids is None:
        ids = [d["id"] for d in selected_demos(project) if d["labels"]["selected"] is True]
    for rid in ids:
        row = project.run(rid)  # Verifies the original payload against its run digest.
        _demo(row)
        yield rid, row["frames"], {}


def _samples(archive, row, frames, stride):
    indices = [*range(0, len(frames) - 1, stride), len(frames) - 1] if stride else []
    samples = {}
    for i, sample in zip(indices, row["samples"], strict=True):
        if (
            type(sample.get("index")) is not int
            or sample["index"] != i
            or not _number(sample.get("time"))
            or sample["time"] != frames[i]["time"]
        ):
            raise ValueError("Image index or timestamp does not match the frame")
        camera = sample["camera"]
        size = camera["width"], camera["height"]
        if not all(type(d) is int and d > 0 for d in size) or size[0] * size[1] > _MAX_PIXELS:
            raise ValueError("Invalid image dimensions")
        files = []
        for channel in _CHANNELS:
            ext = "png" if channel == "rgb" else "npy"
            key = f"{row['path']}/{channel}/{i:06d}.{ext}"
            if sample.get(channel) != key:
                raise ValueError(f"Missing or misaligned {channel} sample")
            info = archive.getinfo(key)
            if info.file_size > 8 * size[0] * size[1] + 65536:
                raise ValueError(f"Oversized {channel} sample")
            files.append((key, info.CRC))
        samples[i] = size, files
    return samples


def _json(archive, key):
    if archive.getinfo(key).file_size > _MAX_JSON_BYTES:
        raise ValueError(f"Oversized dataset member: {key}")
    return json.loads(archive.read(key))


def _zip_rows(path, ids, images):
    with ZipFile(path) as archive:
        if len(archive.infolist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate dataset ZIP member")
        manifest = _json(archive, "manifest.json")
        if manifest["format"] != "virtlab-dataset/1":
            raise ValueError("Unknown dataset format")
        stride = manifest["image_stride"]
        if type(stride) is not int or stride < 0:
            raise ValueError("Invalid image stride")
        if images and not stride:
            raise ValueError("Export a dataset with images enabled")
        if images and (
            manifest["depth_unit"] != "m" or manifest["segmentation"] != ["object_id", "object_type"]
        ):
            raise ValueError("Invalid depth or segmentation format")
        rows = {}
        for pos, row in enumerate(manifest["episodes"]):
            _demo(row)
            if row["path"] != f"episodes/{pos:05d}" or row["id"] in rows:
                raise ValueError("Invalid or duplicate episode reference")
            rows[row["id"]] = row
        for rid in rows if ids is None else ids:
            row = rows[rid]
            frames = _json(archive, row["path"] + "/frames.json")
            if type(row["count"]) is not int or row["count"] != len(frames):
                raise ValueError("Incomplete demonstration")
            yield rid, frames, _samples(archive, row, frames, stride)


def _array(archive, key, shape, dtype):
    # Validate the NPY header before NumPy allocates the advertised array. The
    # exporter writes plain C-order numeric arrays with a version 1.0 header.
    with archive.open(key) as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"Expected a numeric NPY sample: {key}")
        dims, fortran, actual = np.lib.format.read_array_header_1_0(stream)
        if dims != shape or fortran or actual != dtype:
            raise ValueError(f"Invalid image shape or dtype: {key}")
        if stream.tell() + np.prod(shape) * actual.itemsize != archive.getinfo(key).file_size:
            raise ValueError(f"Invalid image length: {key}")
        stream.seek(0)
        array = np.load(stream, allow_pickle=False)
    return torch.from_numpy(array)


def _image_tensors(archive, sample):
    (width, height), files = sample
    for key, crc in files:
        if archive.getinfo(key).CRC != crc:
            raise ValueError("Dataset image changed after indexing")
    rgb, depth, segmentation = (key for key, _ in files)
    with archive.open(rgb) as stream, Image.open(stream, formats=("PNG",)) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError("Invalid RGB image")
        color = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()
    metres = _array(archive, depth, (height, width), np.float32)
    if not torch.isfinite(metres).all():
        raise ValueError("Non-finite depth sample")
    labels = _array(archive, segmentation, (height, width, 2), np.int32)
    return dict(rgb=color, depth=metres, segmentation=labels.permute(2, 0, 1).contiguous())


class DemonstrationDataset(Dataset):
    """Snapshot authorised actions from a Project or a virtlab-dataset/1 ZIP.

    The default is the project's selected demonstrations or the demonstrations
    explicitly exported into a ZIP. Pass run_ids to select their order or a subset.
    Each sample pairs float32 [time, pick_xyz, place_xyz] with [x, y, z, gap].
    The terminal observation has no outgoing action and is excluded, even if
    the exporter recorded an image there. Index is the original frame number.

    images=True needs an image ZIP. Only sampled frames are returned, with
    uint8 RGB [3,H,W], float32 depth [H,W] in metres and int32 segmentation
    [2,H,W] (object ID, object type). Use a DataLoader and move the resulting
    batch tensors to CUDA in the training process, never in a loader worker.
    """

    def __init__(self, source: Project | str | PathLike, *, run_ids=None, images=False):
        if isinstance(run_ids, str):
            run_ids = [run_ids]
        ids = tuple(run_ids) if run_ids is not None else None
        if ids is not None and (not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("Expected distinct episode IDs")
        if type(images) is not bool:
            raise TypeError("images must be a boolean")
        self.images = images
        self._path = None
        if isinstance(source, (str, PathLike)):
            path = Path(source).expanduser().resolve(strict=True)
            rows = _zip_rows(path, ids, images)
            if images:
                self._path = path
        else:
            if images:
                raise ValueError(
                    "Project frames have no stored images. Export a ZIP with images enabled."
                )
            rows = _project_rows(source, ids)
        self._metadata = []
        episodes, values = [], []
        size = None
        try:
            with closing(rows):
                for episode, (rid, frames, samples) in enumerate(rows):
                    episodes.append(rid)
                    for index, time, effective, row in _actions(frames):
                        if images and index not in samples:
                            continue
                        sample = samples.get(index) if images else None
                        if sample is not None:
                            if size is not None and sample[0] != size:
                                raise ValueError("All batched images must have the same dimensions")
                            size = sample[0]
                        self._metadata.append((episode, index, time, effective, sample))
                        values.append(row)
        except (BadZipFile, KeyError, AttributeError, TypeError, IndexError) as exc:
            raise ValueError(f"Invalid demonstration dataset: {exc}") from exc
        if not values:
            raise ValueError("No training demonstrations selected")
        self.episode_ids = tuple(episodes)
        self._values = torch.tensor(values, dtype=torch.float32, device="cpu")

    def __len__(self):
        return len(self._metadata)

    def _item(self, i, archive=None):
        i = operator.index(i)
        episode, index, time, effective, sample = self._metadata[i]
        values = self._values[i].clone()
        item = dict(
            observation=values[:7],
            action=values[7:],
            episode=episode,
            id=self.episode_ids[episode],
            index=index,
            time=time,
            effective=effective,
        )
        if sample:
            item.update(_image_tensors(archive, sample))
        return item

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        """Open the ZIP once per batch, so spawned workers never share a file cursor."""
        if self._path is None:
            return [self._item(i) for i in indices]
        with ZipFile(self._path) as archive:
            return [self._item(i, archive) for i in indices]
