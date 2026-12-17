"""Connect the master transport to replay and to the headless control clock."""

from __future__ import annotations

import time

import mujoco as mj
import numpy as np
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel

from .._experiments import branch_checkpoint
from ..access import Access
from ..compute import gamepad_ready
from ..dependencies import MissingModel, restore_builtin
from ..robots import _teleop
from ..runs import Episode, can_branch_at, nearest, record_robot
from ..sensors import replay


def stick(value):
    return _teleop.stick(value)


class Teleop:
    def __init__(self, project, interval, gamepad=False, *, episode=None):
        self.episode = episode or Episode(
            project, kind="demo", action_source="manual", interval=interval
        )
        self.initial_length = len(self.episode.frames)
        self.command = np.array(self.episode.world.action, dtype=np.float64)
        self.held = set()
        self.pad = None
        if gamepad and gamepad_ready():
            import glfw

            if glfw.init():
                self.pad = next(
                    (
                        j
                        for j in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1)
                        if glfw.joystick_is_gamepad(j)
                    ),
                    None,
                )

    def grip(self, key):
        _teleop.grip(self.command, key)

    def step(self):
        state = None
        if self.pad is not None:
            import glfw

            glfw.poll_events()
            state = glfw.get_gamepad_state(self.pad)
        _teleop.integrate(self.command, self.episode.world.frequency, self.held, state)
        self.episode.step(self.command)


class Transport:
    def bound_world(self, state, seed=0, *, standalone=False):
        try:
            return self.media.world(state, seed, standalone=standalone)
        except MissingModel as error:
            ref = state["robot"]
            try:
                if restore_builtin(self.project, ref, Access(self.project, self.prefs["plugins"])):
                    return self.media.world(state, seed, standalone=standalone)
            except (ValueError, OSError):
                pass
            self.model_error = str(error)
            # The stand-in is only for editing the workbench. Never feed it
            # recorded qpos or use this temporary state for a simulation.
            self.state = {**self.project.state(), "robot": None}
            self.ui.update(debug=None, debug_time=0.0)
            return self.media.world(self.state)

    def prepare(self):
        self.model_error = ""
        if self.mode not in ("scene", "debug"):
            return
        rid = self.ui.get("debug") if self.mode == "debug" else None
        standalone = False
        if self.recording:
            e = self.teleop.episode
            self.world = e.world
            self.frames = e.frames
            self.frame = self.frames[-1]
            self.state = e.definition["state"]
        elif rid:
            r = self.media.run(rid)
            d = r["definition"]
            self.state = d["state"]
            standalone = r["kind"] == "robot"
            self.world = self.bound_world(self.state, d.get("seed", 0), standalone=standalone)
            self.frames = [self.world.frame()] if self.model_error else r["frames"]
            self.frame = self.frames[nearest(self.frames, self.current_time())]
        else:
            self.state = self.project.state()
            self.world = self.bound_world(self.state)
            self.frames = [self.world.frame()]
            self.frame = self.frames[0]
        self.scene = self.state["scene"]
        self.robot = self.state["robot"]
        self.other_robot = bool(
            self.robot and (standalone or self.robot["kind"] != "panda" or not self.robot["verified"])
        )
        k = self.mode + "_selection"
        if self.other_robot:
            if self.ui.get(k) not in ["project", "robot", *[j["name"] for j in self.robot["joints"]]]:
                self.ui[k] = "robot"
        elif self.ui.get(k) not in [*self.scene, "arm", "base", "gripper", "project"]:
            self.ui[k] = "bin" if self.mode == "scene" else "cube"

    def current_time(self):
        return float(self.ui.get(self.mode + "_time", 0.0))

    def duration(self):
        if self.mode == "debug":
            return self.teleop.episode.duration if self.recording else self.frames[-1]["time"]
        if self.mode in ("datasets", "experiments"):
            ids = (
                [self.ui.get("demo")]
                if self.mode == "datasets"
                else [self.ui.get(k) for k in ("original", "branch")]
            )
            return max([self.media.run(rid)["frames"][-1]["time"] for rid in ids if rid] or [10.0])
        return 10.0

    def seek(self, t, *, playback=False):
        if self.mode in ("training", "scene") or self.recording:
            return
        t = float(np.clip(t, 0, self.duration()))
        if self.mode == "debug":
            frame = self.frames[nearest(self.frames, t)]
            if frame is self.frame:
                # A manual scrub often visits the same recorded frame many
                # times. Preserve playhead anchoring without repeating camera
                # sampling, inspector refreshes or the render request. A joint
                # preview has a distinct frame object and still gets restored.
                self.ui["debug_time"] = frame["time"]
                if self.playing and not playback:
                    self.set_playing(True)
                return
            self.frame = frame
            self.ui["debug_time"] = self.frame["time"]
            self.page.draw()
        else:
            self.ui[self.mode + "_time"] = t
            self.page.seek(t)
        if self.playing and not playback:
            self.set_playing(True)
        if self.chat:
            self.chat.refresh()

    def play(self):
        if self.mode == "scene" or (
            self.mode == "debug" and not self.ui.get("debug") and not self.recording
        ):
            return self.run_debug(play=True)
        if self.mode == "training":
            return self.page._primary()
        if self.mode == "datasets" and not self.ui.get("demo"):
            return self.notice(self.t("请先录制一条示范。", "Record a demonstration first."))
        if self.mode == "experiments" and not (self.ui.get("original") or self.ui.get("branch")):
            return self.notice(self.t("请先运行一次仿真。", "Run a simulation first."))
        if not self.playing and self.current_time() >= self.duration() - 0.0001:
            self.seek(0)
        self.set_playing(not self.playing)

    def set_playing(self, value):
        self.playing = value
        self.set_frame_pacing()
        if value:
            self.started = time.perf_counter()
            self.started_at = self.current_time()
        self.status()

    def step(self, direction=1):
        if self.mode == "training":
            history = self.page.history
            if history:
                idx = history.index(self.page._metric()) + direction
                self.page._graph_selected(history[max(0, min(len(history) - 1, idx))]["steps"])
            return
        if self.mode == "scene" or (
            self.mode == "debug" and not self.ui.get("debug") and not self.recording
        ):
            self.run_debug()
            if self.mode != "debug" or not self.ui.get("debug"):
                return
        self.set_playing(False)
        if self.recording:
            if direction > 0:
                self.advance()
        else:
            if self.mode == "debug":
                frames = self.frames
            elif self.mode == "datasets":
                frames = self.media.run(self.ui["demo"])["frames"] if self.ui.get("demo") else []
            else:
                records = [
                    self.media.run(self.ui[k])["frames"]
                    for k in ("original", "branch")
                    if self.ui.get(k)
                ]
                frames = max(records, key=lambda xs: xs[-1]["time"], default=[])
            if frames:
                idx = nearest(frames, self.current_time())
                self.seek(frames[max(0, min(idx + direction, len(frames) - 1))]["time"])

    def reset(self):
        if self.recording:
            self.stop_record()
        elif self.mode == "training":
            self.ui["checkpoint"] = None
            self.page.refresh()
        elif self.mode == "scene":
            self.page.center.reset_view()
        else:
            self.set_playing(False)
            self.seek(0.0)

    def set_frame_pacing(self):
        # Qt presents through the OS compositor. Pace observer updates at the
        # screen's reported rate, without changing the simulation clock.
        hz = self.screen().refreshRate() or 60.0
        interval = max(4, round(1000 / hz)) if self.prefs.get("vsync", True) else 4
        if self.playing:
            self.clock.start(interval)
        else:
            self.clock.stop()

    def animate(self):
        if not self.playing or not self.isVisible():
            return
        t = (time.perf_counter() - self.started) * self.prefs["speed"] + self.started_at
        if self.recording:
            while self.teleop.episode.world.time < t and not self.teleop.episode.done:
                self.teleop.step()
            self.advance(redraw_only=True)
            if self.teleop.episode.done:
                self.stop_record()
        else:
            self.seek(t, playback=True)
            if t >= self.duration():
                self.set_playing(False)

    def interval(self):
        return self.prefs["interval"] if self.prefs["checkpoints"] else 0.0

    def _run_error(self, error):
        if isinstance(error, MissingModel):
            text = self.t(
                "请重新导入缺失模型，或在场景中选择 Panda。",
                "Reimport the missing model or select Panda in Scene.",
            )
        elif isinstance(error, PermissionError) and "observations" in str(error):
            text = self.t(
                "当前评测规则未授权控制器所需的观测。请在「仿真 → 评测规则」中核对。",
                "Check the observations allowed by Sim → Evaluation Rules for this controller.",
            )
        else:
            text = self.t("无法开始运行。", "Could not start the run.")
        self.message(f"{text}\n{error}")

    def run_debug(self, *, play=False, policy=None, kind="debug"):
        if self.recording:
            return
        if self.model_error:
            self._run_error(MissingModel(self.model_error))
            return
        self.set_playing(False)
        state = self.project.state()
        robot = state["robot"]
        if robot and (robot["kind"] != "panda" or not robot["verified"]):
            if kind == "demo" or policy is not None:
                self.message(
                    self.t(
                        "抓放示范和抓放策略需要匹配的 Panda。",
                        "Pick-and-place demonstrations and policies require a matched Panda.",
                    )
                )
                return
            if not robot["verified"]:
                self.message(
                    self.t(
                        "尚未匹配控制器。可在属性中逐关节检查。",
                        "No matching controller. Inspect individual joints in Properties.",
                    )
                )
                return
        try:
            if robot and robot["kind"] != "panda":
                rid = record_robot(self.project)
            else:
                e = Episode(self.project, kind=kind, interval=self.interval(), policy=policy)
                rid = e.finish()
        except (OSError, ValueError, RuntimeError) as exc:
            self._run_error(exc)
            return
        self.ui.update(debug=rid, debug_time=0.0)
        if kind == "demo":
            self.ui.update(demo=rid, datasets_time=0.0)
            self.switch("datasets")
        else:
            self.switch("debug")
        if play:
            self.set_playing(True)

    def start_record(self, *, episode=None):
        if self.recording:
            return self.stop_record()
        robot = self.project.state()["robot"]
        if episode is None and robot and (robot["kind"] != "panda" or not robot["verified"]):
            self.message(
                self.t("遥操作示范需要已匹配的 Panda。", "Teleoperation requires a matched Panda.")
            )
            return
        try:
            self.teleop = Teleop(
                self.project,
                self.interval(),
                bool(self.prefs["plugins"]["gamepad"]["enabled"]),
                episode=episode,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self._run_error(exc)
            return
        self._before_recording = self.ui.get("debug"), self.ui.get("debug_time", 0.0)
        self.recording = True
        self.ui.update(debug=None, debug_time=self.teleop.episode.world.time)
        self.switch("debug")
        self.set_playing(False)
        self.page.center.setFocus()
        self.notice(
            self.t(
                "空格开始或暂停 · WASD 平移 · Q/E 升降 · C/V 夹紧或松开 · Enter 保存",
                "Space to run/pause · WASD move · Q/E height · C/V grip/release · Enter saves",
            ),
            10000,
        )

    def advance(self, redraw_only=False):
        if not redraw_only and not self.teleop.episode.done:
            self.teleop.step()
        self.frame = self.frames[-1]
        self.ui["debug_time"] = self.frame["time"]
        self.page.draw()

    def stop_record(self):
        if not self.recording:
            return
        self.playing = False
        self.recording = False
        e = self.teleop.episode
        target = "debug"
        note = ""
        if len(e.frames) > self.teleop.initial_length:
            rid = e.save()
            self.ui.update(debug=rid, debug_time=e.world.time)
            if e.kind == "branch":
                self.ui.update(
                    original=e.definition["parent"], branch=rid, experiments_time=e.definition["at"]
                )
                target = "experiments"
                note = self.t("已保存调试分支 ", "Branch saved ") + rid
            else:
                self.ui.update(demo=rid, datasets_time=e.world.time)
                note = self.t("已保存示范 ", "Recorded ") + rid
        else:
            self.ui["debug"], self.ui["debug_time"] = self._before_recording
        self.teleop = None
        self.switch(target)
        if note:
            self.notice(note)

    def teleop_target(self, x, y, z):
        if self.recording:
            self.teleop.command[:3] = [x, y, z]

    def pose(self, name, value):
        self.set_playing(False)
        if self.recording:
            return
        world = self.world
        if self.other_robot:
            # The cached session can be at the standing preview, not the
            # playhead. Validate on this frame and leave its live state intact.
            saved = world.snapshot()
            try:
                world.replay(self.frame)
                pose = world.pose({name: value})
                # pose() zeroes velocity for static inspection. Recompute the
                # sensors with the recorded motion, controls and targets.
                self.frame = world.replay({**self.frame, "qpos": pose["qpos"]})
            finally:
                world.restore(saved)
        else:
            model = world.model
            data = mj.MjData(model)
            replay(model, data, self.frame)
            data.joint(name).qpos[0] = value
            if name.startswith("finger"):
                for key in ("finger_joint1", "finger_joint2"):
                    data.joint(key).qpos[0] = value
            mj.mj_forward(model, data)
            self.frame = {**self.frame, "qpos": data.qpos.tolist(), "ee": data.site("tcp").xpos.tolist()}
        self.page.draw()
        self.notice(self.t("关节预览 · 原记录未修改", "Joint preview · Original preserved"))

    def branch(self, rid, at):
        if not rid or not self.can_change_project():
            return
        run = self.media.run(rid)
        if run["kind"] == "robot":
            self.message(
                self.t(
                    "独立机器人记录仅支持回放和对比。",
                    "Standalone robot runs support replay and comparison only.",
                )
            )
            return
        try:
            checkpoint = branch_checkpoint(run, at)
        except (KeyError, TypeError, ValueError, OverflowError):
            self.message(
                self.t("保存点不完整，只能回放或重新开始。", "Incomplete checkpoint. Replay or restart.")
            )
            return
        if checkpoint is None:
            self.message(self.t("该时间之前没有保存点。", "No checkpoint before this time."))
            return
        self.set_playing(False)
        t = self.t
        if not can_branch_at(run, checkpoint, manual=True):
            self.message(
                t("已到运行终点，请选择更早的保存点。", "Run ended. Select an earlier checkpoint.")
            )
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(t("新建调试分支", "New Debug Branch"))
        form = QFormLayout(dialog)
        form.addRow(QLabel(f"{rid}    ·    {checkpoint:.2f} s"))
        fields = []
        for axis in "XY":
            field = QDoubleSpinBox()
            field.setRange(-40, 40)
            field.setDecimals(2)
            field.setSuffix(" cm")
            if axis == "Y" and run["result"].get("reason") == "rim_collision":
                field.setValue(4 if run["definition"].get("place_offset", [0, 0])[1] < 0 else -4)
            fields.append(field)
            form.addRow(t("放置偏移 ", "Placement offset ") + axis, field)
        manual = QCheckBox(t("从保存点手动接管", "Take manual control from this checkpoint"))
        manual.toggled.connect(lambda checked: [field.setDisabled(checked) for field in fields])
        if not can_branch_at(run, checkpoint, manual=False):
            manual.setChecked(True)
            manual.setEnabled(False)
            manual.setToolTip(
                t("示范在此结束，只能手动接管。", "Recording ended. Take manual control to continue.")
            )
        form.addRow(manual)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        if manual.isChecked():
            try:
                episode = Episode.branch(self.project, rid, at, manual=True)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self._run_error(exc)
                return
            self.start_record(episode=episode)
        else:
            self.create_branch(rid, at, [f.value() / 100 for f in fields])

    def create_branch(self, rid, at, offset):
        if not self.can_change_project():
            return
        try:
            obj = Episode.branch(self.project, rid, at, offset=offset)
            new = obj.finish()
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self._run_error(exc)
            return
        self.ui.update(original=rid, branch=new, experiments_time=obj.definition["at"])
        self.switch("experiments")
        return new
