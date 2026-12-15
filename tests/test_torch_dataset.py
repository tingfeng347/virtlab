"""Real demonstrations and exported sensor streams through a PyTorch DataLoader."""

import io
import json
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from virtlab.learning.policy import KNOTS, Policy
from virtlab.project import Project
from virtlab.runs import Episode
from virtlab.sensors import export_dataset

torch = pytest.importorskip("torch")

from virtlab.pytorch.dataset import DemonstrationDataset  # noqa: E402
from virtlab.pytorch.policy import TorchPolicy  # noqa: E402


def _demo(project, steps=5, selected=True, seed=7):
    recording = Episode(project, kind="demo", seed=seed, action_source="manual")
    for i in range(steps):
        recording.step([0.40 + 0.001 * i, -0.002 * i, 0.15, 0.07 - 0.002 * i])
    return recording.save(selected=selected)


def _check_item(item, row, index):
    frame = row["frames"][index]
    obs = frame["obs"]
    assert item["index"] == index and item["id"] == row["id"]
    assert item["time"] == frame["time"]
    assert item["effective"] == row["frames"][index + 1]["time"]
    for key, reference in (
        ("observation", [obs["time"], *obs["pick"], *obs["place"]]),
        ("action", frame["action"]),
    ):
        assert item[key].device.type == "cpu" and item[key].dtype == torch.float32
        np.testing.assert_array_equal(item[key].numpy(), np.asarray(reference, np.float32))


def test_only_selected_project_demos_are_loaded_by_default(tmp_path):
    project = Project.create(tmp_path / "项目 01")
    first = _demo(project, selected=False)
    with pytest.raises(ValueError, match="selected"):
        DemonstrationDataset(project)
    second = _demo(project, steps=1, seed=19)
    for kind in ("debug", "evaluation"):
        other = Episode(project, kind=kind).save()
        with pytest.raises(PermissionError):
            DemonstrationDataset(project, run_ids=[other])
    selected = DemonstrationDataset(project)
    assert isinstance(selected, torch.utils.data.Dataset)
    assert selected.episode_ids == (second,) and len(selected) == 1
    _check_item(selected[0], project.run(second), 0)
    with pytest.raises(IndexError):
        selected[1]
    with pytest.raises(ValueError, match="images"):
        DemonstrationDataset(project, images=True)

    dataset = DemonstrationDataset(project, run_ids=[second, first])
    assert len(dataset) == 6 and dataset.episode_ids == (second, first)
    assert dataset[0]["episode"] == 0 and dataset[1]["episode"] == 1
    assert set(dataset[1]) == {"episode", "index", "id", "time", "effective", "observation", "action"}
    dataset[2]["action"].zero_()
    row = project.run(first)
    for i in range(5):
        _check_item(dataset[i + 1], row, i)

    path = tmp_path / "记录 01.zip"
    export_dataset(project, [first, second], path)
    with pytest.raises(ValueError, match="images"):
        DemonstrationDataset(path, images=True)
    restored = DemonstrationDataset(str(path), run_ids=[second, first])
    path.unlink()  # Numeric samples are independent of both the ZIP and project.
    for a, b in zip(dataset, restored, strict=True):
        assert a.pop("id") == b.pop("id")
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_current_and_recorded_protocols_must_both_authorise_features(tmp_path):
    project = Project.create(tmp_path / "lab")
    eligible = _demo(project)
    project.configure(protocol={"observations": ["time", "pick"]})
    denied = _demo(project)
    with pytest.raises(PermissionError, match="place"):
        DemonstrationDataset(project, run_ids=[eligible])
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    with pytest.raises(PermissionError, match="place"):
        DemonstrationDataset(project, run_ids=[denied])
    assert len(DemonstrationDataset(project, run_ids=eligible)) == 5


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    root = tmp_path_factory.mktemp("torch-dataset")
    project = Project.create(root / "项目 02")
    ids = [_demo(project), _demo(project, steps=2, seed=31)]
    path = root / "示范 数据.zip"
    manifest = export_dataset(project, ids, path, image_stride=2, camera="wrist", width=96, height=64)
    return path, manifest, [project.run(rid) for rid in ids]


def test_sensor_arrays_and_original_action_indices_survive_batched_spawn(images, monkeypatch):
    path, manifest, rows = images
    dataset = DemonstrationDataset(path, images=True)
    assert len(dataset) == 4
    expected = [(0, 0), (0, 2), (0, 4), (1, 0)]
    with ZipFile(path) as archive:
        for pos, (ep, i) in enumerate(expected):
            item = dataset[pos]
            _check_item(item, rows[ep], i)
            sample = manifest["episodes"][ep]["samples"][i // 2]
            assert item["time"] == sample["time"] and item["episode"] == ep
            with archive.open(sample["rgb"]) as stream, Image.open(stream) as image:
                np.testing.assert_array_equal(item["rgb"].numpy(), np.asarray(image).transpose(2, 0, 1))
            for key in ("depth", "segmentation"):
                with archive.open(sample[key]) as stream:
                    reference = np.load(stream, allow_pickle=False)
                if key == "segmentation":
                    reference = reference.transpose(2, 0, 1)
                np.testing.assert_array_equal(item[key].numpy(), reference)
    if sys.platform == "darwin":
        # torch_shm_manager sockets must fit the 103-byte Unix socket path limit.
        monkeypatch.setenv("TMPDIR", "/tmp")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, num_workers=2, multiprocessing_context="spawn", timeout=60
    )
    batches = list(loader)
    assert [b["index"].tolist() for b in batches] == [[0, 2], [4, 0]]
    assert batches[1]["id"] == [row["id"] for row in rows]
    for channel, shape, dtype in (
        ("rgb", (2, 3, 64, 96), torch.uint8),
        ("depth", (2, 64, 96), torch.float32),
        ("segmentation", (2, 2, 64, 96), torch.int32),
        ("observation", (2, 7), torch.float32),
        ("action", (2, 4), torch.float32),
    ):
        assert batches[0][channel].shape == shape and batches[0][channel].dtype == dtype
        expected = torch.stack([dataset[i][channel] for i in range(4)])
        torch.testing.assert_close(torch.cat([b[channel] for b in batches]), expected, rtol=0, atol=0)


def test_random_batches_share_one_short_lived_reader(images, monkeypatch):
    from virtlab.pytorch import dataset as module

    opened = []

    def tracked(*args):
        opened.append(ZipFile(*args))
        return opened[-1]

    monkeypatch.setattr(module, "ZipFile", tracked)
    data = DemonstrationDataset(images[0], images=True)
    assert len(opened) == 1 and opened[0].fp is None
    loader = torch.utils.data.DataLoader(data, batch_sampler=[[3, 1, 1, 2]])
    batch = next(iter(loader))
    assert len(opened) == 2 and opened[-1].fp is None
    assert batch["index"].tolist() == [0, 2, 2, 4]
    assert batch["episode"].tolist() == [1, 0, 0, 0]
    assert torch.equal(batch["rgb"][1], batch["rgb"][2])


def test_invalid_sources_do_not_produce_partial_training_samples(images, tmp_path):
    path = images[0]
    with pytest.raises(ValueError, match="distinct"):
        DemonstrationDataset(path, run_ids=["EP_001", "EP_001"])
    with pytest.raises(ValueError, match="EP_999"):
        DemonstrationDataset(path, run_ids=["EP_001", "EP_999"])
    malformed = tmp_path / "not-a-dataset.zip"
    malformed.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Invalid demonstration dataset"):
        DemonstrationDataset(malformed)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:0"])
def test_a_batch_can_drive_a_real_torch_update(images, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dataset = DemonstrationDataset(images[0])
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, pin_memory=device.startswith("cuda"))
    batch = next(iter(loader))
    x = batch["observation"].to(device, non_blocking=True)
    y = batch["action"].to(device, non_blocking=True)
    source = Policy("bc", np.zeros((KNOTS, 5)), duration=1.0)
    model = TorchPolicy(source).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.weights.detach().clone()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and not torch.equal(before, model.weights)
    assert model.weights.device.type == device.split(":")[0]


def _rewrite(images, destination, change):
    with ZipFile(images[0]) as archive:
        files = {key: archive.read(key) for key in archive.namelist()}
    manifest = json.loads(files["manifest.json"])
    row = manifest["episodes"][0]
    key = row["path"] + "/frames.json"
    frames = json.loads(files[key])
    change(row, frames, files)
    files["manifest.json"] = json.dumps(manifest)
    files[key] = json.dumps(frames)
    with ZipFile(destination, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return destination


@pytest.mark.parametrize(
    "change, error",
    [
        (lambda ep, f, z: ep.update(kind="evaluation"), PermissionError),
        (lambda ep, f, z: ep["definition"].update(split="test"), PermissionError),
        (lambda ep, f, z: f[-1].update(purpose="formal"), PermissionError),
        (lambda ep, f, z: ep["definition"]["state"]["protocol"].pop("observations"), PermissionError),
        (lambda ep, f, z: f[0]["obs"].pop("pick"), PermissionError),
        (lambda ep, f, z: f[1]["obs"].update(time=1.0), ValueError),
        (lambda ep, f, z: f[1].update(effective=f[1]["time"]), ValueError),
        (lambda ep, f, z: f[1].pop("action"), ValueError),
        (lambda ep, f, z: f[0].update(action=[1, 2, 3, float("nan")]), ValueError),
        (lambda ep, f, z: f[1]["obs"].update(place=[1, 2]), ValueError),
        (lambda ep, f, z: f[-1].update(action=f[1]["action"]), ValueError),
        (lambda ep, f, z: ep["samples"][0].update(time=1.0), ValueError),
        (lambda ep, f, z: ep["samples"][0].update(rgb=ep["samples"][1]["rgb"]), ValueError),
        (lambda ep, f, z: z.pop(ep["samples"][0]["depth"]), ValueError),
    ],
)
def test_rejects_privileged_or_misaligned_data(images, tmp_path, change, error):
    path = _rewrite(images, tmp_path / "corrupt.zip", change)
    with pytest.raises(error):
        DemonstrationDataset(path, images=True)


def test_rejects_object_arrays_before_deserializing_and_detects_replaced_files(images, tmp_path):
    def change(ep, frames, files):
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header, dict(descr="|O", fortran_order=False, shape=(64, 96))
        )
        files[ep["samples"][0]["depth"]] = header.getvalue()

    path = _rewrite(images, tmp_path / "replaced.zip", lambda *args: None)
    original = DemonstrationDataset(path, images=True)
    _rewrite(images, path, change)
    with pytest.raises(ValueError, match="changed"):
        original[0]
    damaged = DemonstrationDataset(path, images=True)
    with pytest.raises(ValueError, match="dtype"):
        damaged[0]
