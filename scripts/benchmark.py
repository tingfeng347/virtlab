"""Local repeatable throughput and replay measurements. No user projects or preferences."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def physics(robot):
    from virtlab.physics import PandaWorld
    from virtlab.robots import RobotSession, builtin

    arm = robot == "panda"
    world = PandaWorld() if arm else RobotSession(builtin(robot))
    duration = 10 if arm else 4
    elapsed = []
    for attempt in range(8):
        world.reset()
        t = time.perf_counter()
        if arm:
            for _ in range(duration * 50):
                world.step(world.expert())
        else:
            for _ in range(duration * 50):
                world.step(0.02)
        wall = time.perf_counter() - t
        if attempt:
            elapsed.append(wall)
        assert abs(world.data.time - duration) < 1e-6
        assert world.score()["success"] if arm else world.frame()["height"] > 0.26
    dt = world.model.opt.timestep
    median = statistics.median(elapsed)
    return {
        "repeats": len(elapsed),
        "simulated_seconds": duration,
        "physics_dt": dt,
        "control_calls": duration * 50,
        "median_seconds": round(median, 4),
        "steps_per_second": round(duration / dt / median),
        "real_time_factor": round(duration / median, 2),
    }


def make_project(tmp, robot):
    from virtlab.access import Access
    from virtlab.project import Project
    from virtlab.robots import builtin
    from virtlab.runs import Episode, record_robot

    project = Project.create(tmp / "lab")
    if robot == "panda":
        original = Episode(project, place_offset=(0, -0.094), interval=0.2).finish()
        branch = Episode.branch(project, original, 3.8, offset=(0, 0.04)).finish()
        assert project.run(branch)["result"]["success"]
    else:
        access = Access(project)
        access.robot(builtin("go2"), save=True)
        original = record_robot(project)
        access.robot(builtin("go2_menagerie"), save=True)
        branch = record_robot(project)
        assert all(project.run(key)["result"]["success"] for key in (original, branch))
    project.put("example", {"debug": original, "original": original, "branch": branch})
    return project


def replay(tmp, robot, mode, size, samples, quality, *, shadows=True, msaa=4):
    from PySide6.QtWidgets import QApplication

    from virtlab import graphics
    from virtlab.access import Preferences
    from virtlab.desktop.window import Workbench

    app = QApplication(["VirtLab"])
    app.setStyle("Fusion")
    project = make_project(tmp, robot)
    project.put("layout", {"mode": mode, "debug_time": 0.0, "experiments_time": 0.0})
    settings = {"confirm_exit": False, "quality": quality, "shadows": shadows, "msaa": msaa}
    w = Workbench(project, settings, Preferences(tmp / "prefs"))
    w.resize(*size)
    w.show()
    for _ in range(5):
        app.processEvents()
    assert (w.width(), w.height()) == tuple(size)
    panes = [w.page.center] if mode == "debug" else w.page.panes
    keys = [pane.image.cacheKey() for pane in panes]
    assert len(panes) == (1 if mode == "debug" else 2)
    elapsed = []
    duration = w.duration()
    for i in range(-10, samples):
        target = (i % samples + 0.5) * duration / samples
        start = time.perf_counter_ns()
        w.seek(target)
        # Dispatch the zero-time render signal, then the resulting paint events.
        app.processEvents()
        app.processEvents()
        end = time.perf_counter_ns()
        for index, pane in enumerate(panes):
            assert not pane.error and not pane.image.isNull() and not pane._draw_timer.isActive()
            assert pane.image.cacheKey() != keys[index], "Stale replay frame"
            keys[index] = pane.image.cacheKey()
            assert abs(pane.frame["time"] - target) < 0.011
        if i >= 0:
            elapsed.append((end - start) * 1e-6)
    viewport = graphics.current()
    result = {
        "window": size,
        "qt_platform": app.platformName(),
        "renderer": viewport.get("renderer"),
        "shadows": shadows,
        "requested_msaa": msaa,
        "msaa": viewport.get("msaa"),
        "quality": quality,
        "render_sizes": [[v.image.width(), v.image.height()] for v in panes],
        "side_camera": mode == "debug" and w.page.inspector.camera is not None,
        "samples": len(elapsed),
        "median_ms": round(statistics.median(elapsed), 2),
        "p95_ms": round(sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1], 2),
        "mean_updates_per_second": round(1000 / statistics.mean(elapsed), 2),
    }
    w.close()
    app.processEvents()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/benchmark.json")
    parser.add_argument("--size", type=int, nargs=2, default=(1586, 992))
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--quality", choices=["high", "medium", "low"], default="high")
    parser.add_argument("--no-shadows", action="store_true", help="Disable viewport shadows")
    parser.add_argument("--msaa", type=int, choices=[0, 2, 4, 8], default=4)
    parser.add_argument(
        "--preload-torch",
        action="store_true",
        help="Import PyTorch before creating the viewport to compare GPU selection on hybrid laptops",
    )
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 20 <= args.samples <= 200:
        parser.error("Choose 20 to 200 samples (each Go2 recording has 201 frames).")
    if args.one:
        robot, mode = args.one
        if args.preload_torch and mode != "physics":
            __import__("torch")
        row = (
            physics(robot)
            if mode == "physics"
            else replay(
                Path.cwd(),
                robot,
                mode,
                args.size,
                args.samples,
                args.quality,
                shadows=not args.no_shadows,
                msaa=args.msaa,
            )
        )
        if sys.platform == "win32":
            # The Unix resource module is unavailable on Windows.
            row["peak_rss_mib"] = None
        else:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row["peak_rss_mib"] = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
        print(json.dumps(row))
        return
    import mujoco
    import PySide6

    result = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        mujoco=mujoco.__version__,
        pyside=PySide6.__version__,
        preload_torch=args.preload_torch,
        runs={},
    )
    if sys.platform == "darwin":
        result["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        result["memory_bytes"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    for robot in ("panda", "go2"):
        for mode in ("physics", "debug", "experiments"):
            key = f"{robot}/{mode}"
            with tempfile.TemporaryDirectory() as home:
                env = {**os.environ, "HOME": home, "USERPROFILE": home, "QT_QPA_PLATFORM": "offscreen"}
                run = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--one", robot, mode],
                    env=env,
                    cwd=home,
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                    timeout=180,
                )
                row = json.loads(run.stdout.strip().splitlines()[-1])
                result["runs"][key] = row
                print(key, row, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
