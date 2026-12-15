"""Run a bounded set of VirtLab CLI operations in a dedicated Docker context."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import bundle_limits

PROJECT = "/tmp/virtlab-project"
LABEL = "org.virtlab.remote"
# Request only the fields we need. In particular, never retrieve image environment variables.
INSPECT = (
    '{{.Id}}|{{.Name}}|{{index .Config.Labels "' + LABEL + '"}}|{{.State.Running}}|'
    "{{.HostConfig.NetworkMode}}|"
    "{{if or .Mounts .HostConfig.Privileged .HostConfig.PortBindings .HostConfig.PublishAllPorts}}"
    "unsafe{{else}}ok{{end}}"
)

# A fixed, self-contained binary transfer adapter for existing VirtLab images.
# Only file bytes cross stdin/stdout. No remote path is taken from the user.
TRANSFER = r"""
import hashlib, os, subprocess, sys, tempfile
from pathlib import Path

mode, project, *args = sys.argv[1:]
cli = [sys.executable, "-m", "virtlab", "-p", project]

def copy(source, target):
    sha = hashlib.sha256()
    while chunk := source.read(1024 * 1024):
        sha.update(chunk)
        target.write(chunk)
    return sha

with tempfile.TemporaryDirectory() as directory:
    bundle = Path(directory) / "experiment.vlab"
    if mode == "upload":
        if os.path.lexists(project):
            sys.exit("Remote project already exists. Use a new dedicated container.")
        with bundle.open("xb") as output:
            received = copy(sys.stdin.buffer, output)
        if received.hexdigest() != args[0]:
            sys.exit("Incomplete or changed project upload")
        sys.exit(subprocess.call([*cli, "unpack", str(bundle)]))
    if mode == "download":
        output = bundle
        command = ["pack", str(output), *args]
    elif mode == "torch-export":
        output = Path(directory) / "policy.pt"
        command = ["torch-export", args[0], str(output), *args[1:]]
    else:
        sys.exit("Invalid transfer mode")
    result = subprocess.run([*cli, *command], stdout=subprocess.DEVNULL)
    if result.returncode:
        sys.exit(result.returncode)
    with output.open("rb") as source:
        sha = copy(source, sys.stdout.buffer)
    sys.stdout.buffer.write(sha.digest())
"""


def matching(pattern):
    def check(value):
        if not re.fullmatch(pattern, value):
            raise argparse.ArgumentTypeError(f"Expected {pattern}")
        return value

    return check


def parser():
    root = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    root.add_argument("--context", required=True, type=matching(r"[A-Za-z0-9][A-Za-z0-9_.-]*"))
    root.add_argument("--container", required=True, type=matching(r"virtlab-[A-Za-z0-9][A-Za-z0-9_.-]*"))
    commands = root.add_subparsers(required=True, dest="command")
    create = commands.add_parser("create", help="Start a new dedicated container from a local image")
    create.add_argument("--image", required=True, type=matching(r"[A-Za-z0-9][A-Za-z0-9._/@:-]*"))
    create.add_argument("--gpus", choices=["all"])
    commands.add_parser("upload", help="Import one local .vlab into a fresh container").add_argument(
        "file", type=Path
    )
    job = matching(r"(?:PPO|BC)_[0-9]+")
    run = matching(r"(?:RUN|BR|EP|ROBOT)_[0-9]+")
    pull = commands.add_parser("download", help="Save a full experiment to a new local .vlab")
    pull.add_argument("file", type=Path)
    choice = pull.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run", type=run)
    choice.add_argument("--job", type=job)
    pull.add_argument("--include-assets", action="store_true", help="Include redistributable assets")
    for command in ("hardware", "status", "robot"):
        commands.add_parser(command)
    trial = commands.add_parser("run")
    trial.add_argument("--kind", choices=["debug", "evaluation", "demo"], default="debug")
    trial.add_argument("--seed", type=int, default=0)
    trial.add_argument("--interval", type=float, default=1.0)
    trial.add_argument("--place", type=float, nargs=2)
    trial.add_argument("--idle", action="store_true")
    train = commands.add_parser("train")
    train.add_argument("algorithm", choices=["bc", "ppo"])
    train.add_argument("--iterations", type=int)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--device", type=matching(r"cpu|torch:cpu|auto|(?:cuda|rocm|xpu|npu)(?::[0-9]+)?")
    )
    train.add_argument("--batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    for command in ("pause", "resume", "stop", "metrics"):
        commands.add_parser(command).add_argument("job", type=job)
    for command in ("evaluate", "torch-export"):
        sub = commands.add_parser(command)
        sub.add_argument("job", type=job)
        version = sub.add_mutually_exclusive_group()
        version.add_argument("--initial", action="store_true")
        version.add_argument("--iteration", type=int)
        if command == "evaluate":
            sub.add_argument("--seeds", nargs="+", type=int)
        else:
            sub.add_argument("file", type=Path)
    return root


def arguments(args):
    """Translate validated values only. Never forward an arbitrary command or free-form flags."""
    if args.command == "download":
        flags = ["--run", args.run] if args.run else ["--job", args.job]
        return flags + (["--include-assets"] if args.include_assets else [])
    flags = []
    if args.command == "train":
        flags.append(args.algorithm)
        options = {
            k: vars(args)[k] for k in ("batch_size", "learning_rate") if vars(args)[k] is not None
        }
        if options:
            flags += ["--options", json.dumps(options, allow_nan=False)]
    if getattr(args, "job", None):
        flags.append(args.job)
    for name in ("kind", "seed", "interval", "place", "device", "iterations", "iteration", "seeds"):
        value = getattr(args, name, None)
        if value is not None:
            flags += ["--" + name, *map(str, value if isinstance(value, list) else [value])]
    for name in ("idle", "initial"):
        if getattr(args, name, False):
            flags.append("--" + name)
    return flags


def sha256(file):
    result = hashlib.sha256()
    while block := file.read(1024 * 1024):
        result.update(block)
    return result


def upload(command, path):
    if path.suffix.lower() != ".vlab" or path.is_symlink() or not path.is_file():
        raise ValueError("Choose a regular .vlab file")
    with path.open("rb") as stream:
        with ZipFile(stream) as bundle:
            # Match the importer's size limits and reject unrelated ZIP payloads locally.
            entries = bundle.infolist()
            names = bundle.namelist()
            bundle_limits.check(len(entries), sum(item.file_size for item in entries))
            if names.count("manifest.json") != 1 or any(item.flag_bits & 1 for item in entries):
                raise ValueError("Expected an unencrypted VirtLab bundle within import limits")
            manifest = json.loads(bundle.read("manifest.json"))
            if (
                not isinstance(manifest, dict)
                or manifest.get("format") != "virtlab/1"
                or not manifest.get("revisions")
                or not isinstance(manifest.get("files"), dict)
                or sorted(names) != sorted(["manifest.json", *manifest["files"]])
            ):
                raise ValueError("Invalid VirtLab bundle or unexpected files")
        stream.seek(0)
        expected = sha256(stream).hexdigest()
        stream.seek(0)
        command("upload", expected, stdin=stream)


def download(command, args, path):
    suffix = ".pt" if args.command == "torch-export" else ".vlab"
    if path.suffix.lower() != suffix or path.exists() or path.is_symlink():
        raise ValueError(f"Choose a new {suffix} file")
    # Verify the trailing SHA-256 before publishing the received data. An atomic
    # link will also refuse a destination created while the download was running.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        with tempfile.NamedTemporaryFile(dir=temp, delete=False) as stream:
            command(args.command, *arguments(args), stdout=stream)
            size = stream.seek(0, os.SEEK_END) - hashlib.sha256().digest_size
            if size <= 0:
                raise ValueError("Incomplete transfer")
            stream.seek(size)
            expected = stream.read()
            stream.truncate(size)
            stream.seek(0)
            actual = sha256(stream)
            if actual.digest() != expected:
                raise ValueError("Download checksum mismatch")
        os.link(stream.name, path)
    print(
        json.dumps({"file": str(path), "bytes": size, "sha256": actual.hexdigest()}, ensure_ascii=False)
    )


def execute(args):
    def docker(*values, stdin=subprocess.DEVNULL, stdout=None):
        return subprocess.run(
            ["docker", "--context", args.context, *values], stdin=stdin, stdout=stdout, check=True
        )

    if args.command == "create":
        docker(
            "run",
            "--detach",
            "--init",
            "--pull=never",
            "--network=none",
            "--label",
            LABEL + "=1",
            "--name",
            args.container,
            *(["--gpus", "all"] if args.gpus else []),
            "--entrypoint",
            "sleep",
            args.image,
            "infinity",
        )
        return

    def target():
        result = docker(
            "container", "inspect", "--format", INSPECT, args.container, stdout=subprocess.PIPE
        )
        identity, *flags = result.stdout.decode().strip().split("|")
        if not re.fullmatch("[a-f0-9]{64}", identity) or flags != [
            "/" + args.container,
            "1",
            "true",
            "none",
            "ok",
        ]:
            raise ValueError("Expected a running, isolated VirtLab container created with 'create'")
        return identity

    def transfer(mode, *values, **io):
        flags = ["-i"] if mode == "upload" else []
        docker("exec", *flags, target(), "python", "-c", TRANSFER, mode, PROJECT, *values, **io)

    if args.command == "upload":
        upload(transfer, args.file.expanduser())
    elif args.command in ("download", "torch-export"):
        download(transfer, args, args.file.expanduser())
    else:
        project = [] if args.command == "hardware" else ["-p", PROJECT]
        docker("exec", target(), "python", "-m", "virtlab", *project, args.command, *arguments(args))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        execute(args)
    except subprocess.CalledProcessError as exc:
        print(f"Remote operation failed (exit {exc.returncode})", file=sys.stderr)
        return 1
    except (OSError, ValueError, BadZipFile, NotImplementedError) as exc:
        print(f"VirtLab: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
