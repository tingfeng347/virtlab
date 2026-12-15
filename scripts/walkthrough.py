"""Capture the tutorial in the actual Qt workbench using a private copy of the packaged sample."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FPS = 25
SIZE = (1586, 992)


def exercise(tmp, source, encoder):
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialogButtonBox, QDoubleSpinBox, QPushButton

    from virtlab.access import Preferences
    from virtlab.desktop import startup_project
    from virtlab.desktop.prefs_defaults import defaults
    from virtlab.desktop.window import Workbench

    app = QApplication(["VirtLab"])
    app.setStyle("Fusion")
    prefs = Preferences(tmp / "profile")
    config = {**defaults(), "confirm_exit": False, "project_dir": str(tmp / "projects")}
    project = startup_project(None, config, sample=source)
    original = project.run("RUN_002")
    assert original["result"]["reason"] == "rim_collision"
    w = Workbench(project, config, prefs)
    w.resize(*SIZE)
    w.move(app.primaryScreen().availableGeometry().center() - w.rect().center())
    w.show()
    frames = 0
    chapters = {}
    failures = []

    def section(title):
        chapters[title] = frames / FPS
        print(f"{frames / FPS:5.2f} s    {title}", flush=True)

    def take(seconds=1 / FPS, *modals):
        nonlocal frames
        app.processEvents()
        app.processEvents()
        img = QImage(*SIZE, QImage.Format_RGB32)
        img.fill(Qt.black)
        with QPainter(img) as painter:
            for widget in (w, *modals):
                widget.render(painter, widget.mapToGlobal(QPoint()) - w.mapToGlobal(QPoint()))
        if w.mode in ("scene", "debug"):
            assert not w.page.center.error and not w.page.center.image.isNull()
        if w.mode == "experiments":
            assert all(not pane.error and not pane.image.isNull() for pane in w.page.panes)
        if w.mode == "datasets":
            assert all(not view.frame.isNull() for view in w.page.views)
        for _ in range(round(seconds * FPS)):
            encoder.stdin.write(img.constBits())
            frames += 1

    def click(button):
        assert button.isEnabled() and button.isVisible()
        QTest.mouseClick(button, Qt.LeftButton)

    def play(start, end):
        w.seek(start)
        w.set_playing(True)
        w.clock.stop()  # Use a deterministic media clock for this recording.
        for i in range(round((end - start) * FPS)):
            w.seek(start + i / FPS, playback=True)
            take()
        w.set_playing(False)
        w.seek(end)
        take(0.76)

    def modal(trigger, inspect):
        def visit():
            d = app.activeModalWidget()
            try:
                assert d is not None
                inspect(d)
            except BaseException as exc:
                failures.append(exc)
                if d:
                    d.done(0)

        QTimer.singleShot(150, visit)
        trigger()
        if failures:
            raise failures[0]
        QTest.qWait(125)

    def confirm_branch(d):
        fields = d.findChildren(QDoubleSpinBox)
        assert [v.value() for v in fields] == [0.0, 4.0]
        take(2.0, d)
        click(d.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok))

    def preview_color(d):
        take(1.0, d)
        d.open_picker()
        picker = d._picker
        picker.field.selectAll()
        QTest.keyClicks(picker.field, "#3978E8")
        QTest.qWait(220)
        assert w.prefs["accent"] == "#3978E8"
        take(1.48, d, picker)
        click(picker.confirm)
        d.cancel()

    def import_go2(d):
        assert d.report["verified"] and d.report["kind"] == "go2"
        assert not d.image.error
        take(2.0, d)
        click(d.apply_btn)

    try:
        QTest.qWait(250)
        assert w.ui["debug"] == "RUN_002" and w.current_time() == 4.2
        section("调试 · 回放碰沿")
        take(1.0)
        play(4.2, 8.4)
        w.seek(4.2)
        section("Agent · 检查原因并新建分支")
        click(w.agent_button)
        QTest.qWait(120)
        message = w.chat.session["messages"][-1]
        assert message["tool"] == "branch" and abs(message["args"]["time"] - 3.8) < 1e-6
        take(2.4)
        button = next(b for b in w.chat.widget.findChildren(QPushButton) if "新建调试分支" in b.text())
        modal(lambda: click(button), confirm_branch)
        assert w.mode == "experiments" and w.ui["branch"] == "BR_002"
        assert project.run("RUN_002")["digest"] == original["digest"]
        assert project.run("BR_002")["result"]["success"]
        if w.chat:
            click(w.agent_button)
        section("实验 · 3.80 秒后同步对比")
        play(3.8, 9.4)
        section("数据集 · EP_006 放置片段")
        click(w.tabs[3])
        QTest.qWait(950)
        assert w.ui["demo"] == "EP_006"
        take(1.28)
        w.page.locate("3")
        assert w.current_time() == 6.5
        take(0.8)
        play(6.5, 9.5)
        section("训练 · PPO_003 检查点")
        click(w.tabs[2])
        QTest.qWait(650)
        assert w.ui["job"] == "PPO_003" and w.page.history
        take(1.8)
        w.page._graph_selected(w.page.history[4]["steps"])
        QTest.qWait(650)
        assert w.page._metric()["iteration"] == 5
        take(1.2)
        section("外观 · 自定义强调色并撤销")
        click(w.tabs[1])
        modal(w.settings, preview_color)
        assert w.prefs["accent"] == "#F78721" and w.current_time() == 4.2
        section("场景 · 亮色主题和建模建议")
        w.toggle_theme()
        click(w.tabs[0])
        QTest.qWait(200)
        take(1.16)
        click(w.agent_button)
        QTest.qWait(150)
        assert w.chat.session["messages"][-1]["tool"] == "edit"
        take(1.8)
        click(w.agent_button)
        section("导入 Go2 · 核对映射并运行起立")
        modal(w.import_dialog, import_go2)
        assert w.other_robot and w.robot["kind"] == "go2"
        w.run_debug()
        QTest.qWait(180)
        play(0, 3.6)
        assert project.run(w.ui["debug"])["result"]["success"]
        return {
            "frames": frames,
            "fps": FPS,
            "size": SIZE,
            "chapters": chapters,
            "seconds": frames / FPS,
            "original": original["result"]["reason"],
            "branch": project.run("BR_002")["result"]["reason"],
            "stand": project.run(w.ui["debug"])["result"]["reason"],
        }
    finally:
        w.close()


def chapter_track(movie, result):
    """Use the captured UI events as exact chapter boundaries without re-encoding."""
    chapters = result["chapters"]
    ends = [*list(chapters.values())[1:], result["seconds"]]
    items = [";FFMETADATA1", "title=VirtLab · 桌面抓放"]
    for (title, start), end in zip(chapters.items(), ends, strict=True):
        items += [
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={round(start * 1000)}",
            f"END={round(end * 1000)}",
            f"title={title}",
        ]
    metadata = movie.with_suffix(".ffmeta")
    metadata.write_text("\n".join(items) + "\n", encoding="utf-8")
    dest = movie.with_name("chapters.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            movie,
            "-f",
            "ffmetadata",
            "-i",
            metadata,
            "-map",
            "0:v:0",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )
    os.replace(dest, movie)


def main():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("This optional capture uses local ffmpeg and ffprobe executables")
    dest = ROOT / "dist"
    source = ROOT / "build/example"
    if not (source / "project.virtlab").is_file():
        raise SystemExit("Build the tutorial first with scripts/package.py")
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        home = Path(temp)
        os.environ.update(HOME=temp, USERPROFILE=temp, QT_QPA_PLATFORM="offscreen")
        movie = home / "VirtLab-操作演示.mp4"
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            result = exercise(home, source, encoder)
        if encoder.returncode:
            raise RuntimeError("Video encoding failed")
        chapter_track(movie, result)
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_read_frames,width,height,duration:chapter=start_time,end_time:chapter_tags=title",
                    "-of",
                    "json",
                    movie,
                ]
            )
        )
        [stream] = probe["streams"]
        assert {c["tags"]["title"]: float(c["start_time"]) for c in probe["chapters"]} == result[
            "chapters"
        ]
        assert abs(float(probe["chapters"][-1]["end_time"]) - result["seconds"]) < 0.01
        assert int(stream["nb_read_frames"]) == result["frames"]
        assert [stream["width"], stream["height"]] == list(SIZE)
        assert abs(float(stream["duration"]) - result["seconds"]) < 0.01
        os.replace(movie, dest / movie.name)
        log = ROOT / "artifacts/walkthrough.json"
        log.parent.mkdir(exist_ok=True)
        log.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(result)


if __name__ == "__main__":
    main()
