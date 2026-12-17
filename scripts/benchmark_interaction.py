"""Compare real input handlers in isolated source or packaged applications."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/interaction.json")
    parser.add_argument("--executable", type=Path, help="Frozen VirtLab-CLI executable")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT,
        help="Alternate source tree measured with this same diagnostic",
    )
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--dpi-scale", type=float, choices=(1.0, 1.25, 1.5))
    parser.add_argument("--robot", choices=("panda", "go2"), nargs="+", default=["panda", "go2"])
    parser.add_argument(
        "--mode",
        choices=("scene", "debug", "experiments"),
        nargs="+",
        default=["scene", "debug", "experiments"],
    )
    args, forwarded = parser.parse_known_args()
    if args.executable and args.source_root.resolve() != ROOT:
        parser.error("--source-root cannot be combined with --executable")
    out = args.out.resolve()
    runs = {}
    for robot in args.robot:
        for mode in args.mode:
            with tempfile.TemporaryDirectory(prefix="virtlab-interaction-") as temporary:
                work = Path(temporary)
                result = work / "result.json"
                if args.executable:
                    command = [str(args.executable.resolve()), "benchmark-interaction"]
                else:
                    # Load this harness while all application imports come from the
                    # selected tree, so a pristine baseline needs no CLI backport.
                    bootstrap = (
                        "import importlib.util,sys; "
                        "s=importlib.util.spec_from_file_location("
                        "'virtlab.desktop.interaction_benchmark',sys.argv.pop(1)); "
                        "m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; "
                        "s.loader.exec_module(m); m.main()"
                    )
                    command = [
                        sys.executable,
                        "-c",
                        bootstrap,
                        str(ROOT / "virtlab/desktop/interaction_benchmark.py"),
                    ]
                command += [
                    "--robot",
                    robot,
                    "--mode",
                    mode,
                    "--work",
                    str(work),
                    "--out",
                    str(result),
                    *forwarded,
                ]
                env = {
                    **os.environ,
                    "HOME": str(work),
                    "USERPROFILE": str(work),
                    "PYTHONPATH": str(args.source_root.resolve()),
                    "PYTHONUTF8": "1",
                }
                if args.native:
                    env.pop("QT_QPA_PLATFORM", None)
                else:
                    env["QT_QPA_PLATFORM"] = "offscreen"
                if args.dpi_scale is not None:
                    env.pop("QT_SCALE_FACTOR", None)
                    env["QT_SCREEN_SCALE_FACTORS"] = str(args.dpi_scale)
                child = subprocess.run(
                    command,
                    cwd=work,
                    env=env,
                    timeout=300,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                )
                if child.returncode:
                    raise RuntimeError(f"{robot}/{mode} failed ({child.returncode}):\n{child.stderr}")
                row = json.loads(result.read_text(encoding="utf-8"))
                runs[f"{robot}/{mode}"] = row
                # Preserve completed cases when a later case fails.
                out.parent.mkdir(parents=True, exist_ok=True)
                pending = out.with_suffix(out.suffix + ".tmp")
                pending.write_text(
                    json.dumps(
                        dict(format="virtlab-interaction-suite/1", runs=runs),
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                pending.replace(out)
                measured = {
                    key: round(value["input_to_draw_complete_ms"]["p50"], 2)
                    for key, value in row["operations"].items()
                    if value["status"] == "measured"
                }
                print(f"{robot}/{mode}: {row['graphics'].get('renderer')} {measured}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(format="virtlab-interaction-suite/1", runs=runs), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
