"""Run python scripts/check_cuda.py --device cuda:0 --out artifacts/cuda.

An NVIDIA GPU and a CUDA build of PyTorch are required. The policy updates run
on that GPU. MuJoCo simulation and held-out evaluation run on the CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def hardware(torch, index, report):
    cuda = torch.cuda
    report.update(
        torch=str(torch.__version__),
        torch_cuda=torch.version.cuda,
        torch_hip=torch.version.hip,
        torch_cuda_is_available=bool(cuda.is_available()),
        visible_devices=int(cuda.device_count()),
    )
    require(not report["torch_hip"], "ROCm/HIP also uses torch.cuda, but cannot verify NVIDIA CUDA")
    require(report["torch_cuda"], "This build of PyTorch has no NVIDIA CUDA runtime")
    require(
        report["torch_cuda_is_available"],
        "CUDA unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES",
    )
    require(index < report["visible_devices"], f"cuda:{index} is outside the visible device range")
    report.update(
        name=cuda.get_device_name(index),
        capability=list(cuda.get_device_capability(index)),
        memory_bytes=int(cuda.get_device_properties(index).total_memory),
    )


def require_storage(value, expected, label):
    import torch

    require(
        value.device.type == expected.type
        and (expected.index is None or value.device.index == expected.index)
        and value.dtype == torch.float32
        and value.data_ptr() != 0,
        f"{label}: expected float32 storage on {expected}, got {value.device} {value.dtype}",
    )


def check_policy(algorithm, weights, device):
    """Exercise the actual updated weights through the differentiable policy."""
    import numpy as np
    import torch

    from virtlab.learning.policy import Policy
    from virtlab.pytorch.policy import TorchPolicy

    reference = Policy(algorithm, weights)
    policy = TorchPolicy.from_policy(reference).to(device=device, dtype=torch.float32)
    samples = [[t, 0.38, 0.01, 0.02, 0.5, -0.2, 0.028] for t in (1.0, 3.8, 4.2, 5.42, 7.2)]
    expected = [reference({"time": x[0], "pick": x[1:4], "place": x[4:]}) for x in samples]
    observations = torch.tensor(samples, device=device, dtype=torch.float32)
    actions = policy(observations)
    actions.square().mean().backward()
    parameter = policy.weights
    gradient = parameter.grad
    require(gradient is not None, f"{algorithm}: backward did not produce a gradient")
    for value in (observations, actions, parameter, gradient):
        require_storage(value, torch.device(device), f"{algorithm}/module")
    magnitude = gradient.abs().sum().item()
    require(math.isfinite(magnitude) and magnitude > 0, f"{algorithm}: invalid policy gradient")
    output = actions.detach().cpu().numpy()
    np.testing.assert_allclose(output, expected, atol=1e-5, rtol=1e-5, equal_nan=False)
    return {
        "action_device": str(actions.device),
        "parameter_device": str(parameter.device),
        "gradient_device": str(gradient.device),
        "gradient_l1": magnitude,
        "max_action_error": float(np.max(np.abs(output - expected))),
    }


def trace_update(algorithm, device):
    """Inspect arithmetic results, ignoring host copies at the NumPy boundary."""
    import numpy as np
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    from virtlab.learning import algorithms, tensor
    from virtlab.learning.policy import KNOTS

    expected = torch.device(device)
    counts = Counter()
    watched = {"add", "sub", "mul", "mean"}
    if algorithm == "bc":
        args = (np.zeros((KNOTS, 5)), np.random.default_rng(42).normal(size=(3, KNOTS, 5)))
    else:
        watched.update(("exp", "sqrt", "sum", "minimum"))
        args = (np.zeros(2), 0.8, np.array([[0.1, -0.1], [-0.1, 0.1]]), np.array([0.3, 0.1]))

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            value = func(*args, **(kwargs or {}))
            op = func.name().split("::")[-1].split(".")[0]
            if op in watched:
                require_storage(value, expected, f"{algorithm}/{op}")
                counts[op] += 1
            return value

    update = f"{algorithm}_update"
    reference, actual = {}, {}
    weights, loss = getattr(algorithms, update)(*args, reference, 0.15)
    with Observe():
        result, measured = getattr(tensor, update)(*args, actual, 0.15, device=device)
    missing = watched - counts.keys()
    require(not missing, f"{update} missing operations: {sorted(missing)}")
    require(reference.keys() == actual.keys(), f"{update} missing optimizer state")
    pairs = [(result, weights), (measured, loss), *((actual[k], reference[k]) for k in reference)]
    for observed, wanted in pairs:
        np.testing.assert_allclose(observed, wanted, rtol=1e-4, atol=1e-5, equal_nan=False)
    return {
        "device": device,
        "float32_ops": dict(counts),
        "max_weight_error": float(np.max(np.abs(result - weights))),
        "loss_error": abs(measured - loss),
        "module": check_policy(algorithm, result, device),
    }


def measure(cuda, index, work):
    """The event interval includes both host orchestration and GPU operations."""
    cuda.synchronize(index)
    cuda.reset_peak_memory_stats(index)
    initial = cuda.memory_allocated(index)
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    stream = cuda.current_stream(index)
    start.record(stream)
    evidence = work()
    end.record(stream)
    end.synchronize()
    span = start.elapsed_time(end)
    allocated = cuda.max_memory_allocated(index) - initial
    require(end.query() and math.isfinite(span) and span >= 0, "CUDA events did not synchronize")
    require(allocated > 0, "No CUDA memory allocation was observed")
    return {**evidence, "event_span_ms": span, "peak_additional_bytes": allocated}


def probe(path, device):
    """Run in a disposable process so no CUDA context is retained during training."""
    report = {"device": device}
    try:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(f"CUDA verification requires PyTorch: {exc}") from exc

        index = int(device.split(":")[1])
        hardware(torch, index, report)
        target = torch.device(device)
        require(target.index == index, "CUDA device ordinal was truncated")

        def smoke():
            values = torch.arange(1, 129, device=target, dtype=torch.float32)
            checksum = values.square().sum()
            require(
                values.device == checksum.device == target, "CUDA tensor landed on a different device"
            )
            observed = checksum.item()
            require(observed == sum(i * i for i in range(1, 129)), "CUDA arithmetic mismatch")
            return {"sum_squares": observed}

        with torch.cuda.device(index):
            require(torch.cuda.current_device() == index, "Could not activate the requested CUDA device")
            report["tensor"] = measure(torch.cuda, index, smoke)
            for algorithm in ("bc", "ppo"):
                report[algorithm] = measure(torch.cuda, index, lambda: trace_update(algorithm, device))
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")


def verify(out, device, report):
    require(
        re.fullmatch(r"cuda:(?:0|[1-9][0-9]{0,2})", device), "Expected an explicit CUDA device: cuda:N"
    )
    report["stage"] = "runtime"
    path = out / "runtime.json"
    child = multiprocessing.get_context("spawn").Process(target=probe, args=(path, device))
    child.start()
    child.join(timeout=120)
    if child.is_alive():
        child.kill()
        child.join()
        raise TimeoutError("CUDA probe took longer than 120 seconds")
    require(not child.exitcode, f"CUDA probe exited with status {child.exitcode}")
    runtime = report["runtime"] = json.loads(path.read_bytes())
    if "error" in runtime:
        raise RuntimeError(runtime["error"])
    require(all(k in runtime for k in ("tensor", "bc", "ppo")), "Incomplete CUDA probe")

    report["stage"] = "training"
    training = out / "training"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/check_accelerator.py"),
        "--device",
        device,
        "--out",
        str(training),
    ]
    with (out / "training.log").open("xb") as log:
        run = subprocess.run(
            cmd,
            cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    require(not run.returncode, f"Training exited with status {run.returncode}. See training.log")
    record = json.loads((training / "summary.json").read_bytes())
    meta = record["compute"]
    require(
        record["passed"]
        and meta["device"] == device
        and meta["engine"] == "torch"
        and meta["runtime"] == runtime["torch_cuda"]
        and meta["torch"] == runtime["torch"]
        and meta["name"] == runtime["name"],
        "Unexpected training device or runtime",
    )
    report["training"] = {}
    for name, count in (("bc", 6), ("ppo", 8)):
        result = record["results"][name]
        before, after = result["before"]["successes"], result["after"]["successes"]
        require(
            result["identical_checkpoints"] == count and after > before,
            f"{name} checkpoint or held-out verification failed",
        )
        report["training"][name] = dict(
            identical_checkpoints=count, before=before, after=after, trials=result["after"]["total"]
        )
    report.update(stage="complete", passed=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="Explicit logical ordinal, e.g. cuda:0")
    parser.add_argument("--out", type=Path, required=True, help="New or empty evidence directory")
    args = parser.parse_args(argv)
    out = args.out.expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Expected a new or empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        passed=False,
        stage="selection",
        device=args.device,
        platform=platform.platform(),
        python=platform.python_version(),
    )
    try:
        verify(out, args.device, report)
    except Exception as exc:
        report["error"] = str(exc) or type(exc).__name__
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
