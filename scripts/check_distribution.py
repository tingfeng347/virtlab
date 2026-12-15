"""Create and verify the local macOS ZIP from a pristine temporary profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import plistlib
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from zipfile import ZipFile

from review_gallery import gallery

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_signatures(app):
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)


class Check:
    def __init__(self, app, directory, out):
        self.tmp = directory
        self.out = out
        home = self.tmp / "测试用户"
        home.mkdir()
        self.env = {
            "HOME": str(home),
            "TMPDIR": str(self.tmp),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8",
            "QT_QPA_PLATFORM": "offscreen",
        }
        self.executable = app / "Contents/MacOS/VirtLab"
        self.example = app / "Contents/Resources/virtlab/desktop/example"
        self.project = self.tmp / "试验 01"
        self.report = {}

    def run(self, *args, project=None, request=None):
        command = [self.executable]
        if project:
            command += ["-p", project]
        command += args
        proc = subprocess.run(
            command,
            input=request or "",
            capture_output=True,
            encoding="utf-8",
            cwd=self.tmp,
            env=self.env,
            timeout=240,
        )
        with (self.out / "commands.log").open("a", encoding="utf-8") as log:
            log.write(" ".join(str(a) for a in command[1:]) + "\n" + proc.stdout + proc.stderr + "\n")
        require(proc.returncode == 0, f"Command failed {args}: {proc.stderr[-1600:]}")
        return proc.stdout.strip()

    def cli(self, *args, project=None, request=None):
        return json.loads(self.run(*args, project=project or self.project, request=request))

    def database(self, sql, project=None):
        path = ((project or self.project) / "project.virtlab").as_uri() + "?mode=ro"
        # A normal read-only WAL connection can still create -shm and -wal files.
        # Only the sealed, checkpointed sample is immutable. Live workers need WAL.
        if project == self.example:
            path += "&immutable=1"
        db = sqlite3.connect(path, uri=True)
        try:
            return db.execute(sql).fetchall()
        finally:
            db.close()

    def check_sample(self):
        results = self.database("select id, result from runs", self.example)
        scores = {k: json.loads(v) for k, v in results}
        require(len(results) == 11, "Unexpected number of sample runs")
        require(scores["RUN_002"]["reason"] == "rim_collision", "Missing original failure")
        require(scores["BR_001"]["success"], "Bundled branch did not succeed")
        state = self.database("select state from revisions order by id desc limit 1", self.example)
        protocol = json.loads(state[0][0])["protocol"]
        require(protocol.get("release_in_bin") is True, "Obsolete tutorial scoring rule")
        jobs = self.database("select id,status from jobs order by rowid", self.example)
        require([key for key, _ in jobs] == ["BC_001", "PPO_002", "PPO_003"], "Missing sample jobs")
        require(all(s == "completed" for _, s in jobs), "Bundled jobs unfinished")
        for job, _ in jobs:
            require((self.example / "jobs" / job / "policy.json").is_file(), "Sample policy missing")
        self.report["tutorial"] = {"runs": len(results), "jobs": dict(jobs), "protocol": protocol}
        print("Tutorial, results and weights verified", flush=True)

    def check_robots(self):
        robots = {}
        for name in ("go2", "go2_menagerie", "panda", "mjx_panda"):
            model = self.cli("import", name)
            require(model["verified"] and model["trial"]["passed"], name)
            require("LICENSE" in model["files"], f"Model license missing: {name}")
            rid = self.cli("robot")
            row = self.cli("status")["runs"][-1]
            require(row["id"] == rid and row["kind"] == "robot", rid)
            if name.startswith("go2"):
                require(row["result"]["success"], row["result"])
            robots[name] = {
                "digest": model["digest"],
                "actuators": len(model["actuators"]),
                "trial": model["trial"],
                "run": row["result"],
            }
        self.report["robots"] = robots
        package = self.tmp / "含模型.vlab"
        self.cli("pack", package, "--run", rid, "--include-assets")
        require(package.is_file(), "Model-inclusive bundle missing at requested path")
        restored = self.cli("unpack", package, project=self.tmp / "含模型")
        require(not restored["missing"] and restored["playback"], "Model closure incomplete")
        self.report["assets_restored"] = True
        print("All four bundled robot variants imported and replay data saved", flush=True)

    def check_experiment(self):
        self.cli("init", "--examples")
        result = self.cli(
            "agent",
            "modeler",
            request=json.dumps(
                {
                    "id": 1,
                    "method": "preview",
                    "params": {"changes": {"bin": {"size": [0.28, 0.18, 0.1]}}},
                }
            )
            + "\n",
        )
        require(result["result"]["diff"][0][0] == "bin.size", "Could not preview Agent changes")
        require(self.cli("scene")["scene"]["bin"]["size"][0] == 0.24, "Preview changed project")
        self.report["modeler_preview"] = result["result"]
        self.cli("branch", "RUN_002", "3.8", "--offset", "0", "0.04")
        status = self.cli("status")
        original, branch = status["runs"][-3], status["runs"][-1]
        require(original["result"]["reason"] == "rim_collision", "Original result changed")
        require(branch["result"]["success"] and branch["id"] == "BR_002", "Cannot create branch")
        self.report["branch"] = {r["id"]: r["result"]["reason"] for r in (original, branch)}
        job = self.cli("train", "bc", "--iterations", "6")
        limit = time.monotonic() + 120
        while True:
            status, error = self.database("select status,error from jobs order by rowid desc limit 1")[0]
            if status == "completed":
                break
            require(
                status in ("queued", "running") and time.monotonic() < limit, f"Worker {status}: {error}"
            )
            time.sleep(0.1)
        require(len(self.cli("metrics", job)) == 6, "Background worker history incomplete")
        runs = self.cli("evaluate", job, "--seeds", "20001", "20002")
        require(len(runs) == 2 and all(r["success"] for r in runs), "Reloaded BC policy failed")
        self.report["worker"] = {"id": job, "iterations": 6, "independent_trials": runs}
        pack = self.tmp / "实验.vlab"
        clone = self.tmp / "迁移副本"
        self.cli("pack", pack, "--run", runs[0]["id"])
        # Match the desktop folder picker, including Windows where a directory
        # cannot be renamed over an existing empty directory.
        clone.mkdir()
        cap = self.cli("unpack", pack, project=clone)
        require(cap["playback"] and not cap["missing"], "Experiment import failed")
        linked = [r["id"] for r in cap["runs"] if r.get("training_job") == job]
        require(linked == [runs[0]["id"]], "Run export scope or provenance mismatch")
        replay = self.cli("evaluate", job, "--seeds", "20001", project=clone)
        require({**replay[0], "id": runs[0]["id"]} == runs[0], "Scores changed after transfer")
        self.report["migration"] = "matching evaluation"
        entire = self.tmp / "训练任务.vlab"
        self.cli("pack", entire, "--job", job)
        bundle = self.cli("unpack", entire, project=self.tmp / "训练迁移")
        linked = [r["id"] for r in bundle["runs"] if r.get("training_job") == job]
        require(linked == [r["id"] for r in runs], "Job export omitted an evaluation")
        self.report["migrated_job_evaluations"] = linked
        dataset = self.tmp / "示范.zip"
        self.cli("dataset", dataset, "EP_006", "--stride", "213")
        with ZipFile(dataset) as z:
            samples = json.loads(z.read("manifest.json"))["episodes"][0]["samples"]
            indices = [s["index"] for s in samples]
            require(indices == [0, 213, 426, 500] and z.testzip() is None, "Incomplete dataset")
            for k in ("rgb", "depth", "segmentation"):
                require(all(sample[k] in z.namelist() for sample in samples), k)
        self.report["dataset_samples"] = len(samples)
        self.report["sample_indices"] = indices
        print(
            "Agent preview, branch, background worker, evaluation, migration and sensors verified",
            flush=True,
        )

    def check_hardware(self, required):
        info = json.loads(self.run("hardware"))
        require(info["graphics"]["available"], f"OpenGL probe failed: {info['graphics']}")
        devices = [item["device"] for item in info["training"]["devices"]]
        require("cpu" in devices, "Missing CPU runtime")
        self.report["hardware"] = info
        if not required:
            return
        require(required in devices, f"Missing {required}: {info['training']}")
        self.report["accelerator"] = {}
        for algorithm in ("bc", "ppo"):
            job = self.cli("train", algorithm, "--device", required, "--wait")
            history = self.cli("metrics", job)
            require(history and all(m["device"] == required for m in history), "Unexpected fallback")
            initial = self.cli("evaluate", job, "--initial", "--seeds", "20001", "20002")
            final = self.cli("evaluate", job, "--seeds", "20001", "20002")
            require(not any(r["success"] for r in initial), f"Invalid {algorithm} baseline")
            require(
                len(final) == 2 and all(r["success"] for r in final), f"{algorithm} evaluation failed"
            )
            weights, portable = self.tmp / f"{job}.pt", self.tmp / f"{job}.json"
            exported = self.cli("torch-export", job, weights)
            converted = self.cli("torch-import", weights, portable)
            require(
                exported["policy_sha256"] == converted["policy_sha256"] == history[-1]["policy_sha256"],
                f"PyTorch weight exchange changed {job}",
            )
            repeated = self.cli("torch-evaluate", weights, "--seeds", "20001", "20002")
            require(
                len(repeated) == len(final)
                and all({**a, "id": b["id"]} == b for a, b in zip(repeated, final, strict=True)),
                f"PyTorch inference differs for {job}",
            )
            self.report["accelerator"][job] = {
                "device": required,
                "updates": len(history),
                "torch_policy_sha256": exported["policy_sha256"],
                "torch_replay": repeated,
                "initial": initial,
                "final": final,
            }
        print(f"{required} tensor updates and independent BC/PPO evaluation verified", flush=True)

    def check_views(self, compact):
        sizes = [("ui", 1586, 992, "zh", 100)]
        if compact:
            sizes += [
                ("laptop", 1280, 800, "zh", 100),
                ("laptop-en", 1280, 800, "en", 125),
                ("small-en", 820, 570, "en", 125),
            ]
        self.report["views"] = []
        for key, w, h, lang, scale in sizes:
            folder = self.out / key
            self.run("review", folder, "--size", str(w), str(h), "--lang", lang, "--scale", str(scale))
            rows = json.loads((folder / "geometry.json").read_bytes())
            require(len(rows) == 40 and all(r["width"] == w and r["height"] == h for r in rows), key)
            gallery(folder)
            self.report["views"].append(
                {"width": w, "height": h, "lang": lang, "scale": scale, "screens": len(rows)}
            )
            print(f"Verified 40 captures at {w} × {h} {lang} {scale}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/distribution")
    parser.add_argument("--compact", action="store_true", help="Also test laptop and compact layouts")
    parser.add_argument("--require-device", help="Also train BC and PPO with this accelerator")
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("The distribution check runs on the Mac that builds the .app")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    (out / "commands.log").write_text("")
    app = DIST / "VirtLab.app"
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    package = DIST / f"VirtLab-macOS-{platform.machine()}.zip"
    verify_signatures(app)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        archive = root / package.name
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", app, archive], check=True
        )
        archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
        dest = root / "解压 验证"
        subprocess.run(["ditto", "-x", "-k", archive, dest], check=True)
        restored = dest / app.name
        verify_signatures(restored)
        info = plistlib.loads((restored / "Contents/Info.plist").read_bytes())
        check = Check(restored, root, out)
        require(
            info["CFBundleShortVersionString"] == check.run("--version") == version, "Version mismatch"
        )
        check.report.update(
            version=version,
            sha256=archive_hash,
            platform=platform.platform(),
            bytes=archive.stat().st_size,
        )
        check.check_sample()
        check.check_experiment()
        check.check_hardware(args.require_device)
        check.check_robots()
        check.check_views(args.compact)
        output = (out / "commands.log").read_text()
        check.report["depth_warnings"] = output.count("ARB_clip_control unavailable")
        require(not check.report["depth_warnings"], "Unexpected GL depth mapping")
        verify_signatures(restored)
        check.report["codesign"] = "ad hoc, verified before and after extraction and tests"
        # Publish only a successfully checked ZIP. A failed run leaves previous releases alone.
        os.replace(archive, package)
        (DIST / (package.name + ".sha256")).write_text(archive_hash + "  " + package.name + "\n")
        (out / "distribution.json").write_text(
            json.dumps(check.report, ensure_ascii=False, indent=2) + "\n"
        )
    print(f"{package.name}  {archive_hash}", flush=True)


if __name__ == "__main__":
    main()
