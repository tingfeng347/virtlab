"""Compare two prebuilt VirtLab trees on the same host, with no installs or rebuilds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("frames", "checkpoints", "result", "definition", "labels")
RATES = (25, 50, 60)
ROUNDS = 3


def _stage(name):
    # Remains available to the parent even if the native process crashes.
    Path("stage").write_text(name, encoding="utf-8")


def _capture(name, value):
    path = Path("evidence") / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def _recordings(baseline):
    from virtlab import archive
    from virtlab.access import Access
    from virtlab.project import Project
    from virtlab.robots import builtin
    from virtlab.runs import Episode, record_robot

    p = Project.create("project")

    def keep(name, operation, reason=None):
        _stage("recordings/" + name)
        rid = operation()
        row = p.run(rid)
        for field in FIELDS:
            _capture(f"recordings/{name}/{field}", row[field])
        if baseline and reason and row["result"].get("reason") != reason:
            raise RuntimeError(f"Baseline did not produce the required {reason} example")
        return rid

    def fork(name, parent, at, offset=(0, 0), reason=None):
        return keep(name, lambda: Episode.branch(p, parent, at, offset=offset).finish(), reason)

    original = keep(
        "original",
        lambda: Episode(p, seed=95, interval=0.2, place_offset=(0, -0.094)).finish(),
        "rim_collision",
    )
    # Both processes restore the *same* baseline archive. Recreating a snapshot
    # in each version alone would miss a reader incompatible with older runs.
    _stage("restore-baseline")
    legacy = Path("..") / "legacy.vlab"
    if baseline:
        archive.export(p, legacy, run=original)
    p = archive.unpack(legacy, "restored")
    replay = fork("replay", original, 3.8)
    if baseline and p.run(replay)["frames"] != p.run(original)["frames"]:
        raise RuntimeError("Unmodified continuation diverged from the archived trajectory")
    shifted = fork("shifted", original, 3.8, (0, 0.04), "success")
    nested = fork("nested", shifted, 3.4, (0.01, -0.005))

    _stage("recordings/takeover")
    live = Episode.branch(p, nested, 4.21, manual=True)
    for _ in range(33):
        live.step(live.world.expert())
    manual = keep("takeover", live.save)
    fork("takeover-replay", manual, 4.2)
    changed = fork("takeover-shifted", manual, 4.4, (0.01, 0.001))
    fork("takeover-shifted-replay", changed, 4.2)

    p.configure(simulation={"frequency": 60})
    demo = keep("nonintegral", lambda: Episode(p, kind="demo", interval=0.9).finish())
    fork("nonintegral-replay", demo, 3.6)
    p.configure(simulation={"frequency": 50}, protocol={"timeout": 1.0})
    keep("demo-partial", lambda: Episode(p, kind="demo", interval=0).finish())
    keep("idle", lambda: Episode(p, action_source="idle").finish())
    keep("formal", lambda: Episode(p, kind="evaluation", interval=0.002).finish())

    _stage("recordings/manual")
    short = Episode(p, kind="demo", interval=0, action_source="manual")
    for i in range(23):
        short.step(short.world.expert())
        if i in (3, 9):
            short.checkpoint()
    fork("manual-replay", keep("manual", short.save), 0.13)
    _stage("import-go2")
    Access(p).robot(builtin("go2"), save=True)
    keep("go2", lambda: record_robot(p, 3.22), "standing")
    keep("go2-short", lambda: record_robot(p, 0.05))


def _learning(devices):
    from virtlab.learning import evaluate, train
    from virtlab.learning.episodes import Episodes
    from virtlab.physics import expert_action

    for hz in RATES:
        name = f"evaluation/{hz}Hz"
        _stage(name)
        result = evaluate(expert_action, config={"frequency": hz, "timeout": 3.819}, seeds=[37, 82])
        _capture(name, result)
    _stage("demonstration")
    demo = Episodes().run(expert_action, 33, split="train", record=True)["frames"]
    for frame in demo:
        frame.pop("purpose")
    _capture("demonstration", demo)

    for device in devices:
        for algorithm in ("bc", "ppo"):
            name = f"training/{device.replace(':', '_')}/{algorithm}"
            _stage(name)
            folder = Path("evidence") / name
            metrics = train(
                algorithm,
                folder,
                demos=[demo] if algorithm == "bc" else None,
                config={"timeout": 7.35, "frequency": 25},
                iterations=ROUNDS,
                seed=42,
                options={"device": device, "batch_size": 4},
            )
            if metrics.get("device", "cpu") != device:
                raise RuntimeError(f"Training did not use {device}")
            # Compare actual policy and trainer bytes, including optimizer and RNG states.
            required = ["initial.json", "policy.json"] + [
                f"checkpoints/step_{i:06d}.json" for i in range(1, ROUNDS + 1)
            ]
            for filename in required:
                if not (folder / filename).is_file():
                    raise RuntimeError(f"Missing training output {filename}")


def _worker(root, devices):
    if not sys.flags.isolated or not sys.dont_write_bytecode or any(Path.cwd().iterdir()):
        raise RuntimeError("Worker requires an isolated interpreter and an empty temporary directory")
    _stage("load")
    sys.path.insert(0, str(root))
    import virtlab
    from virtlab.physics.native import _load

    package = root / "virtlab"
    library = Path(_load()[0]._name).resolve()
    if Path(virtlab.__file__).resolve().parent != package or library.parent != package / "physics":
        raise RuntimeError("Loaded Python or native code outside the selected tree")
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source.update(path.relative_to(package).as_posix().encode())
        source.update(hashlib.sha256(path.read_bytes()).digest())
    fingerprint = dict(python_sha256=source.hexdigest(), runtime_sha256=_sha(library))
    Path("source.json").write_text(json.dumps(fingerprint), encoding="utf-8")
    _recordings(Path.cwd().name == "baseline")
    _learning(devices)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _first(a, b, path="$"):
    """Point at the first changed field, including integer/float and signed-zero changes."""
    if type(a) is not type(b):
        return path
    if isinstance(a, dict):
        for key in sorted(a.keys() | b.keys()):
            key_path = f"{path}.{key}" if re.fullmatch(r"[A-Za-z0-9_-]+", key) else path + "[key]"
            if key not in a or key not in b:
                return key_path
            if changed := _first(a[key], b[key], key_path):
                return changed
    elif isinstance(a, list):
        for i, (left, right) in enumerate(zip(a, b)):
            if changed := _first(left, right, f"{path}[{i}]"):
                return changed
        if len(a) != len(b):
            return f"{path}[{min(len(a), len(b))}]"
    elif a != b or (isinstance(a, float) and a.hex() != b.hex()):
        return path
    return None


def _compare(original, current):
    files = {
        p.relative_to(folder).as_posix()
        for folder in (original, current)
        for p in folder.rglob("*.json")
    }
    hashes, differences = {}, []
    for name in sorted(files):
        a, b = original / name, current / name
        old, new = (_sha(p) if p.is_file() else None for p in (a, b))
        hashes[name] = old
        if old != new:
            field = "missing file"
            if old and new:
                try:
                    field = _first(json.loads(a.read_bytes()), json.loads(b.read_bytes())) or "encoding"
                except (UnicodeError, json.JSONDecodeError):
                    field = "invalid JSON"
            differences.append(dict(file=name, field=field, current_sha256=new))
    return dict(passed=bool(files) and not differences, baseline_sha256=hashes, differences=differences)


def verify(baseline, devices):
    report = dict(passed=False, devices=devices, frequencies_hz=RATES, sources={})
    with TemporaryDirectory(prefix="virtlab-compat-") as folder:
        temp = Path(folder)
        for side, tree in (("baseline", baseline), ("current", ROOT)):
            work = temp / side
            work.mkdir()
            # Separate interpreters prevent module, ctypes and MuJoCo state reuse.
            # Device probes spawn their own interpreter without -I/-B, so pass
            # matching import and bytecode settings through the environment.
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            env.update(
                PYTHONPATH=str(tree),
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONNOUSERSITE="1",
                PYTORCH_ENABLE_MPS_FALLBACK="0",
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-B", __file__, "--worker", tree, *devices],
                cwd=work,
                capture_output=True,
                env=env,
            )
            if proc.returncode:
                stage = work / "stage"
                step = stage.read_text(encoding="utf-8") if stage.exists() else "startup"
                report["failure"] = dict(side=side, step=step, exit_code=proc.returncode)
                message = proc.stderr.decode(errors="replace").strip().splitlines()
                detail = message[-1] if message else f"exit {proc.returncode}"
                print(f"{side} / {step}: {detail}", file=sys.stderr)
                return report
            report["sources"][side] = json.loads((work / "source.json").read_bytes())
        report.update(_compare(temp / "baseline/evidence", temp / "current/evidence"))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="A trusted, prebuilt source checkout"
    )
    parser.add_argument(
        "--device",
        action="append",
        default=[],
        help="NumPy CPU always runs. Repeat for torch:cpu, mps, cuda:N, rocm:N, xpu:N or npu:N",
    )
    parser.add_argument("--out", type=Path, help="New JSON report file")
    args = parser.parse_args(argv)
    baseline = args.baseline.expanduser().resolve()
    if baseline == ROOT or not (baseline / "virtlab/__init__.py").is_file():
        parser.error("Provide a separate baseline checkout containing virtlab/")
    devices = list(dict.fromkeys(["cpu", *args.device]))
    if any(
        not re.fullmatch(r"(?:torch:)?cpu|mps|(?:cuda|rocm|xpu|npu):(?:0|[1-9][0-9]*)", d)
        for d in devices
    ):
        parser.error("Use cpu, torch:cpu, mps, cuda:N, rocm:N, xpu:N or npu:N")
    if args.out:
        out = args.out.expanduser().resolve()
        if out.is_relative_to(baseline) or out.exists() or args.out.expanduser().is_symlink():
            parser.error("Select a new JSON file outside the baseline checkout")
    report = verify(baseline, devices)
    if args.out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    checks, differences = report.get("baseline_sha256", {}), report.get("differences", [])
    if checks:
        runs = sum(key.startswith("recordings/") and key.endswith("/frames.json") for key in checks)
        files = sum(key.startswith("training/") for key in checks)
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"{status} · {runs} runs, {len(RATES)} rates, {files} training files, {len(differences)} differences."
        )
        for item in differences[:5]:
            print(f"{item['file']} {item['field']}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(Path(sys.argv[2]), sys.argv[3:])
    else:
        raise SystemExit(main())
