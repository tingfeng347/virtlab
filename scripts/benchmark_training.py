"""Fixed-work PPO CPU sampling benchmark; every sample runs in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percentile(values, quantile):
    values = sorted(values)
    position = (len(values) - 1) * quantile
    lo = int(position)
    hi = min(len(values) - 1, lo + 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _summary(values):
    return {
        "samples": len(values),
        "p50_seconds": statistics.median(values),
        "p95_seconds": _percentile(values, 0.95),
        "max_seconds": max(values),
    }


def _child(args):
    from virtlab.learning import train
    from virtlab.learning.profiling import TrainingProfile
    from virtlab.learning.storage import write

    profile = TrainingProfile()
    last = train(
        "ppo",
        args.out,
        seed=args.seed,
        iterations=args.iterations,
        workers=args.workers[0],
        options={"batch_size": args.batch_size, "device": args.device},
        profile=profile,
    )
    profile.save(args.out / "profile.json", metrics=last)
    files = {
        str(path.relative_to(args.out)): _sha(path)
        for path in args.out.rglob("*.json")
        if path.name not in ("profile.json", "execution.json")
    }
    write(args.out / "checksums.json", files)


def benchmark(args):
    from virtlab.learning.sampling import cpu_budget, validate_workers
    from virtlab.learning.storage import write

    if args.iterations < 2 or args.iterations > 100_000:
        raise ValueError("Use at least two iterations to distinguish cold and warm updates")
    if not 1 <= args.repeat <= 100 or not 2 <= args.batch_size <= 4096:
        raise ValueError("Invalid repeat or batch size")
    for workers in args.workers:
        validate_workers(workers)
    if 1 not in args.workers:
        raise ValueError("Include 1 worker as the deterministic serial reference")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "virtlab.training-benchmark.v1",
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "cpu_sampling_budget": cpu_budget(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "mujoco", "PySide6-Essentials")
            },
        },
        "inputs": {
            "seed": args.seed,
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "device": args.device,
        },
        "foreground_viewport": args.foreground_viewport,
        "build_sha256": {
            str(path.relative_to(ROOT)): _sha(path)
            for path in [
                *(ROOT / "virtlab/learning").glob("*.py"),
                *(ROOT / "virtlab/physics").glob("virtlab_runtime.*"),
            ]
        },
        "timing_scope": "process_total includes interpreter/import startup; training includes first model compilation; warm updates exclude first update; profiling enabled throughout",
        "runs": [],
    }
    baseline = None
    for repetition in range(args.repeat):
        order = (
            args.workers[repetition % len(args.workers) :]
            + args.workers[: repetition % len(args.workers)]
        )
        for workers in order:
            path = args.out / f"workers-{workers}/repeat-{repetition + 1}"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                "--out",
                str(path),
                "--workers",
                str(workers),
                "--iterations",
                str(args.iterations),
                "--seed",
                str(args.seed),
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
            ]
            start = time.perf_counter()
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "PYTHONUTF8": "1",
                },
                timeout=max(180, args.iterations * args.batch_size * 5),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            elapsed = time.perf_counter() - start
            if result.returncode:
                raise RuntimeError(result.stderr[-4000:] or result.stdout[-4000:])
            sample = json.loads((path / "profile.json").read_text(encoding="utf-8"))
            checksums = json.loads((path / "checksums.json").read_text(encoding="utf-8"))
            if baseline is None:
                baseline = checksums
            if checksums != baseline:
                raise AssertionError(f"Deterministic training artefacts differ: {path}")
            row = {
                "workers": workers,
                "repetition": repetition + 1,
                "process_total_seconds": elapsed,
                "training_seconds": sample["wall_seconds"],
                "cold_update_seconds": sample["updates"][0]["wall_seconds"],
                "warm_update_seconds": [u["wall_seconds"] for u in sample["updates"][1:]],
                "controls_per_second": sample["metrics"]["steps"] / sample["wall_seconds"],
                "profile": str((path / "profile.json").relative_to(args.out)),
                "exact_checkpoint_match": True,
            }
            report["runs"].append(row)
            print(json.dumps(row), flush=True)
    report["summary"] = {}
    for workers in args.workers:
        rows = [row for row in report["runs"] if row["workers"] == workers]
        report["summary"][str(workers)] = {
            "process_total": _summary([r["process_total_seconds"] for r in rows]),
            "training": _summary([r["training_seconds"] for r in rows]),
            "cold_update": _summary([r["cold_update_seconds"] for r in rows]),
            "warm_update": _summary([v for r in rows for v in r["warm_update_seconds"]]),
        }
    write(args.out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--foreground-viewport",
        action="store_true",
        help="Label a run made while a foreground viewport is active",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    _child(args) if args.child else benchmark(args)


if __name__ == "__main__":
    main()
