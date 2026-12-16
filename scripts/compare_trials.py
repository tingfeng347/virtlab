"""Compare the deterministic outputs of two local virtlab.learning.verify runs."""

import argparse
import hashlib
import json
from pathlib import Path

GROUPS = {
    "trajectories": "*.json.gz",
    "demonstrations": "sources.json",
    "initial": "initial.json",
    "policies": "policy.json",
    "checkpoints": "step_*.json",
    "metrics": "metrics.json",
    "reports": "evaluation.json",
}


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def _manifest(root):
    report = json.loads((root / "summary.json").read_bytes())
    inputs = root / "inputs.json"
    fingerprint = report.pop("inputs_sha256")
    if fingerprint != _sha(inputs).hex():
        raise ValueError(f"Experiment inputs changed in {root}")
    data = json.loads(inputs.read_bytes())
    # A change of implementation is the purpose of this check. The protocol,
    # simulation, scene and seeds must still be identical.
    environment = {"inputs_sha256": fingerprint, "runtime": data.pop("runtime")}
    data.pop("build_sha256")
    data.pop("files_sha256")
    return report, data, environment


def compare(baseline, current):
    if baseline.samefile(current):
        raise ValueError("Choose two distinct experiment directories")
    old, config, source = _manifest(baseline)
    new, candidate, target = _manifest(current)
    if config != candidate:
        raise ValueError("Different experiment configuration or seeds")
    if old != new or not old["results"]:
        raise ValueError("Different or missing trial summaries")
    groups = {}
    for name, pattern in GROUPS.items():
        left, right = (
            {p.relative_to(root) for p in root.rglob(pattern) if p.is_file()}
            for root in (baseline, current)
        )
        if left != right:
            raise ValueError(f"Unmatched {name} file: {min(left ^ right)}")
        if not left:
            raise ValueError(f"Missing {name} in both experiments")
        digest = hashlib.sha256()
        for relative in sorted(left):
            value = _sha(baseline / relative)
            if value != _sha(current / relative):
                raise ValueError(f"Different {name} file: {relative}")
            digest.update(relative.as_posix().encode() + b"\0" + value)
        groups[name] = {"identical": len(left), "sha256": digest.hexdigest()}
    return {
        "baseline": source,
        "current": target,
        "comparison": groups,
        "results": {k: [s["successes"], s["total"]] for k, s in new["results"].items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.current), indent=2, ensure_ascii=False))
