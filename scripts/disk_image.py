"""Create a local drag-to-install disk image and verify its read-only contents."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import plistlib
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from check_distribution import DIST, ROOT, Check, require, verify_signatures


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if sys.platform != "darwin":
        raise SystemExit("Run on the Mac that built VirtLab.app")
    source = DIST / "VirtLab.app"
    verify_signatures(source)
    target = DIST / f"VirtLab-macOS-{platform.machine()}.dmg"
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    out = ROOT / "artifacts/disk-image"
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        tmp = Path(temp)
        folder = tmp / "stage"
        folder.mkdir()
        subprocess.run(["ditto", source, folder / source.name], check=True)
        (folder / "Applications").symlink_to("/Applications", target_is_directory=True)
        image = tmp / target.name
        subprocess.run(
            ["hdiutil", "create", "-volname", "VirtLab", "-srcfolder", folder, "-format", "UDZO", image],
            check=True,
        )
        subprocess.run(["hdiutil", "verify", image], check=True)
        mount = tmp / "volume"
        mount.mkdir()
        subprocess.run(
            ["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", mount, image], check=True
        )
        try:
            app = mount / source.name
            verify_signatures(app)
            require((mount / "Applications").readlink() == Path("/Applications"), "Broken shortcut")
            info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
            check = Check(app, tmp, out)
            require(
                info["CFBundleShortVersionString"] == check.run("--version") == version,
                "Version mismatch",
            )
            require(
                digest(source / "Contents/MacOS/VirtLab") == digest(check.executable),
                "Executable mismatch",
            )
            check.check_sample()
        finally:
            subprocess.run(["hdiutil", "detach", mount], check=True)
        sha = digest(image)
        check.report.update(
            version=version,
            name=target.name,
            sha256=sha,
            bytes=image.stat().st_size,
            checks=["hdiutil verify", "read-only mount", "codesign", "Applications link", "executable"],
        )
        os.replace(image, target)
        (DIST / (target.name + ".sha256")).write_text(f"{sha}  {target.name}\n")
        (out / "disk-image.json").write_text(
            json.dumps(check.report, ensure_ascii=False, indent=2) + "\n"
        )
        print(target.name, sha)


if __name__ == "__main__":
    main()
