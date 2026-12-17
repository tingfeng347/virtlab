"""Headless VirtLab CLI. Desktop imports remain completely optional at runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def parser():
    p = argparse.ArgumentParser(prog="virtlab", description="VirtLab · 具身智能仿真平台")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-p", "--project", type=Path, default=None)
    commands = p.add_subparsers(dest="command")
    commands.add_parser("gui")
    from .desktop.interaction_benchmark import add_arguments

    add_arguments(commands.add_parser("benchmark-interaction", help=argparse.SUPPRESS))
    c = commands.add_parser("hardware", help="Test OpenGL and optional training devices")
    c.add_argument("--probe", choices=["compute", "graphics", "gamepad"], help=argparse.SUPPRESS)
    if sys.platform == "win32":
        c = commands.add_parser("cuda-env", help="Configure optional CUDA in the lightweight build")
        action = c.add_mutually_exclusive_group(required=True)
        action.add_argument(
            "--python", type=Path, help="Use a trusted Python with NumPy and CUDA PyTorch"
        )
        action.add_argument(
            "--install", action="store_true", help="Download and install a private environment"
        )
        action.add_argument("--detect", action="store_true", help="Check active or managed environments")
        action.add_argument("--cpu", action="store_true", help="Disable external CUDA")
    c = commands.add_parser("review", help="Render an isolated copy for visual review")
    c.add_argument("out", type=Path)
    c.add_argument("--size", nargs=2, type=int, default=[1586, 992])
    c.add_argument("--lang", choices=["zh", "en"], default="zh")
    c.add_argument("--scale", type=int, choices=[75, 90, 100, 110, 125, 150], default=100)
    c.add_argument("--pages", nargs="+")
    c = commands.add_parser("init")
    c.add_argument("--name", default="桌面抓放")
    c.add_argument("--examples", action="store_true")
    c.add_argument("--training", action="store_true")
    commands.add_parser("status")
    commands.add_parser("scene")
    c = commands.add_parser("edit")
    c.add_argument("patch", type=json.loads)
    c.add_argument("--preview", action="store_true")
    for name in ("inspect", "import"):
        c = commands.add_parser(name)
        c.add_argument("model", help="go2, go2_menagerie, panda, mjx_panda or path")
    commands.add_parser("robot")
    c = commands.add_parser("run")
    c.add_argument("--kind", choices=["demo", "debug", "evaluation"], default="debug")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--place", type=float, nargs=2, default=(0.0, 0.0))
    c.add_argument("--policy", type=Path)
    c.add_argument("--interval", type=float, default=1.0)
    c.add_argument("--idle", action="store_true")
    c = commands.add_parser("branch")
    c.add_argument("run")
    c.add_argument("time", type=float)
    c.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0))
    c = commands.add_parser("label")
    c.add_argument("run")
    c.add_argument("--selected", action=argparse.BooleanOptionalAction, default=None)
    c.add_argument("--outcome", choices=["success", "failure", "unknown"])
    c.add_argument("--note")
    c.add_argument("--segments", type=json.loads)
    c = commands.add_parser("dataset")
    c.add_argument("out")
    c.add_argument("runs", nargs="+")
    c.add_argument("--stride", type=int, default=0)
    c = commands.add_parser("train")
    c.add_argument("algorithm", choices=["bc", "ppo"])
    c.add_argument("--iterations", type=int)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--workers", type=int, default=1, help="Independent CPU sampling workers")
    c.add_argument("--options", type=json.loads)
    c.add_argument(
        "--device", help="Optimizer: cpu (default), torch:cpu, auto, cuda:N, rocm:N, xpu:N, npu:N or mps"
    )
    c.add_argument("--wait", action="store_true")
    for name in ("worker", "metrics", "pause", "resume", "stop"):
        commands.add_parser(name).add_argument("job")
    for name in ("evaluate", "torch-export"):
        c = commands.add_parser(name)
        c.add_argument("job")
        version = c.add_mutually_exclusive_group()
        version.add_argument("--initial", action="store_true")
        version.add_argument("--iteration", type=int)
        if name == "torch-export":
            c.add_argument("out", type=Path, help="New VirtLab tensor weights (.pt)")
        else:
            c.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    c = commands.add_parser("torch-import", help="Convert VirtLab tensor weights to data-only JSON")
    c.add_argument("weights", type=Path)
    c.add_argument("out", type=Path)
    c = commands.add_parser("torch-evaluate", help="Evaluate VirtLab tensor weights on this project")
    c.add_argument("weights", type=Path)
    c.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    c = commands.add_parser("agent")
    c.add_argument("role", choices=["modeler", "robot", "researcher"])
    c.add_argument("--write", action="store_true")
    c.add_argument("--iterations", type=int, default=0, help="Total researcher iterations per session")
    c.add_argument(
        "--seconds",
        type=int,
        default=600,
        help="Total session training time checked at iteration boundaries, defaults to 600 s",
    )
    c = commands.add_parser(
        "pack", description="Save a project, optionally with one run or training job."
    )
    c.add_argument("out")
    selection = c.add_mutually_exclusive_group()
    selection.add_argument("--run", help="Include this run, its parents and available training inputs")
    selection.add_argument(
        "--job", help="Include demonstrations, available checkpoints and formal evaluations for this job"
    )
    c.add_argument("--include-assets", action="store_true", help="Include redistributable model files")
    commands.add_parser("unpack").add_argument("file")
    return p


def execute(a):
    c = a.command
    if c == "cuda-env":
        from . import cuda_env

        if not cuda_env.supported():
            raise ValueError("Requires the lightweight Windows build")
        if a.cpu:
            cuda_env.save(None)
            return {"device": "cpu"}
        if a.install:
            return cuda_env.install()
        return cuda_env.detect() if a.detect else cuda_env.choose(a.python)
    if c == "benchmark-interaction":
        from .desktop.interaction_benchmark import run_case, validate

        validate(a)
        run_case(a)
        return {"path": str(a.out)}
    if c == "hardware":
        from . import compute

        if not a.probe:
            return compute.hardware()
        if a.probe == "graphics":
            from . import graphics

            graphics.configure()
            result = graphics.probe()
        elif a.probe == "gamepad":
            import glfw

            result = {"available": bool(glfw.init())}
        else:
            result = compute.probe()
        print("VIRTLAB_PROBE=" + json.dumps(result), flush=True)
        return None
    if c in (None, "gui", "review") or (c == "dataset" and a.stride):
        from . import graphics

        graphics.configure()
    if c == "review":
        from .desktop.review import review

        return review(a.out, a.project, size=a.size, lang=a.lang, scale=a.scale, pages=a.pages)
    if c in (None, "gui"):
        from .desktop import launch

        return launch(a.project)
    from . import archive, jobs, runs
    from .access import Access, Preferences, default_grants
    from .project import Project

    if c == "inspect" and not a.project:
        from .robots import builtin, inspect_robot

        return inspect_robot(Path(a.model) if Path(a.model).is_file() else builtin(a.model))
    if c in ("torch-export", "torch-import", "torch-evaluate"):
        from .storage import export_path

        try:
            from .pytorch import load_weights, save_weights
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"此操作需要 PyTorch · PyTorch runtime required: {exc}") from exc
        project = Project(a.project) if a.project else None
        if not project and c != "torch-import":
            raise ValueError("需要 --project 项目路径")
        if c != "torch-evaluate":
            out = export_path(project, a.out) if project else a.out.expanduser()
            if out.exists() or out.is_symlink():
                raise ValueError(f"请选择新文件 · Output already exists: {out}")
        if c == "torch-export":
            Access(project, Preferences().read().get("plugins", default_grants())).require(
                "export", "files", project.db
            )
            policy, _, _ = jobs.snapshot(project, a.job, initial=a.initial, iteration=a.iteration)
            save_weights(policy, out)
        else:
            policy = load_weights(a.weights)
            if c == "torch-evaluate":
                source = dict(
                    format="virtlab.pt", iteration=policy.iteration, policy_sha256=policy.sha256
                )
                return runs.evaluate(project, policy.as_dict(), a.seeds, source=source)
            policy.save(out)
        return dict(
            path=str(out),
            algorithm=policy.algorithm,
            iteration=policy.iteration,
            policy_sha256=policy.sha256,
        )
    if not a.project:
        raise ValueError("需要 --project 项目路径")
    if c == "init":
        p = Project.create(a.project, a.name)
        if a.examples or a.training:
            from .example import populate

            return populate(p, training=a.training)
        return str(p.db)
    if c == "unpack":
        return archive.capabilities(archive.unpack(a.file, a.project))
    p = Project(a.project)
    if c == "status":
        return {
            "name": p.name,
            "revision": p.state()["revision"],
            "jobs": [
                {
                    **{k: t[k] for k in ("id", "status", "progress", "error")},
                    "compute": t["definition"].get("compute", {"device": "cpu"}),
                }
                for t in jobs.jobs(p)
            ],
            "runs": [{k: r[k] for k in ("id", "kind", "result", "labels")} for r in p.runs()],
        }
    if c == "scene":
        return p.state()
    if c == "edit":
        return p.preview(a.patch) if a.preview else p.edit(a.patch)
    if c in ("inspect", "import"):
        from .robots import builtin

        path = Path(a.model) if Path(a.model).is_file() else builtin(a.model)
        grants = Preferences().read().get("plugins", default_grants())
        return Access(p, grants).robot(path, save=c == "import")
    if c == "robot":
        return runs.record_robot(p)
    if c in ("run", "branch"):
        if c == "run":
            episode = runs.Episode(
                p,
                kind=a.kind,
                seed=a.seed,
                policy=a.policy,
                place_offset=a.place,
                interval=a.interval,
                action_source="idle" if a.idle else "expert",
            )
        else:
            episode = runs.Episode.branch(p, a.run, a.time, offset=a.offset)
        rid = episode.finish()
        return {"id": rid, **p.runs(rid)[0]["result"]}
    if c == "label":
        return p.annotate(
            a.run, selected=a.selected, outcome=a.outcome, note=a.note, segments=a.segments
        )
    if c == "dataset":
        from .sensors import export_dataset

        Access(p, Preferences().read().get("plugins", default_grants())).require("export", "files", p.db)
        export_dataset(p, a.runs, a.out, image_stride=a.stride)
        return a.out
    if c == "train":
        if a.device is not None:
            if a.options is not None and (not isinstance(a.options, dict) or "device" in a.options):
                raise ValueError("Pass device once, with --device or within the options object")
            a.options = {**(a.options or {}), "device": a.device}
        return jobs.submit(
            p,
            a.algorithm,
            seed=a.seed,
            iterations=a.iterations,
            options=a.options,
            detached=not a.wait,
            workers=a.workers,
        )
    if c == "worker":
        return jobs.worker(p, a.job)
    if c == "metrics":
        return jobs.metrics(p, a.job)
    if c in ("pause", "resume", "stop"):
        return jobs.request(p, a.job, c)
    if c == "evaluate":
        return jobs.evaluate(p, a.job, a.seeds, initial=a.initial, iteration=a.iteration)
    if c == "agent":
        from .agent import Tools

        return Tools(p, a.role, writes=a.write, iterations=a.iterations, seconds=a.seconds).serve()
    if c == "pack":
        return str(archive.export(p, a.out, run=a.run, job=a.job, include_assets=a.include_assets))


def main():
    if sys.platform == "win32":
        # Frozen interpreters can ignore PYTHONIOENCODING. Keep redirected
        # JSON, Agent requests and worker logs independent of the ANSI codepage.
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors=stream.errors)
    args = parser().parse_args()
    try:
        result = execute(args)
        if result is not None and sys.stdout is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        if sys.stderr is not None:
            print(f"VirtLab · {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
