"""Project, experiment and editor commands shared by menus and shortcuts."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QCursor, QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import archive, jobs
from ..agent import propose
from ..learning import SkillLibrary
from ..project import Conflict, Project


def popup(parent, items, pos=None):
    menu = QMenu(parent)

    def populate(m, items):
        for item in items:
            if not item:
                m.addSeparator()
                continue
            label, action = item
            if isinstance(action, list):
                populate(m.addMenu(label), action)
            else:
                m.addAction(label, lambda checked=False, fn=action: fn())

    populate(menu, items)
    menu.exec(pos or QCursor.pos())
    menu.deleteLater()


class Actions:
    def menus(self):
        t = self.t
        return [
            (
                t("文件", "File"),
                [
                    (t("新建项目…", "New Project…"), self.new_project),
                    (t("打开项目…", "Open Project…"), self.open_project),
                    (t("保存项目", "Save Project"), lambda: self.save(backup=True, notify=True)),
                    (t("导入机器人…", "Import Robot…"), self.import_dialog),
                    None,
                    (t("导入项目包…", "Import Bundle…"), self.unpack),
                    (t("导出轻量项目包…", "Export Project…"), self.pack),
                    (t("导出完整实验包…", "Export Experiment…"), lambda: self.pack(True)),
                    (
                        t("打开项目目录", "Reveal Project"),
                        lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.root))),
                    ),
                    None,
                    (t("设置…", "Settings…"), self.settings),
                    (t("退出", "Quit"), self.close),
                ],
            ),
            (
                t("编辑", "Edit"),
                [
                    (t("撤销", "Undo"), self.undo),
                    (t("重做", "Redo"), self.redo),
                    (t("添加方块", "Add Cube"), self.add_box),
                    (t("删除所选", "Delete Selected"), self.delete_object),
                    (t("版本记录…", "Revision History…"), self.history),
                ],
            ),
            (
                t("视图", "View"),
                [
                    (t("切换 Agent", "Toggle Agent"), self.toggle_agent),
                    (t("切换左栏", "Toggle Left Dock"), lambda: self.toggle_dock("left")),
                    (t("切换右栏", "Toggle Right Dock"), lambda: self.toggle_dock("right")),
                    (t("聚焦所选", "Focus Selected"), lambda: self.view_tool("focus")),
                    (t("重置布局", "Reset Layout"), self.reset_layout),
                    None,
                    (t("亮色 / 暗色", "Light / Dark"), self.toggle_theme),
                    (t("设置外观…", "Appearance…"), self.settings),
                ],
            ),
            (
                t("仿真", "Sim"),
                [
                    (t("播放 / 暂停", "Play / Pause"), self.play),
                    (t("单步", "Step"), self.step),
                    (t("运行参考控制器", "Run Reference Controller"), lambda: self.run_debug(play=True)),
                    (
                        t("停止并保存示范", "Save Recording")
                        if self.recording
                        else t("遥操作示范…", "Teleoperate…"),
                        self.start_record,
                    ),
                    (t("生成参考示范", "Record Reference Demo"), lambda: self.run_debug(kind="demo")),
                    (t("加载策略…", "Load Policy…"), self.load_policy),
                    (t("技能库", "Skill Library"), self.skills_menu),
                    None,
                    (t("新建训练…", "New Training…"), lambda: self.training_action("new_job")),
                    (t("独立评测…", "Evaluate…"), lambda: self.training_action("evaluate")),
                    (t("发布技能…", "Publish Skill…"), lambda: self.training_action("publish")),
                    (t("评测规则…", "Evaluation Rules…"), self.rules),
                    (t("运行记录…", "Run History…"), self.run_history),
                ],
            ),
            (
                t("帮助", "Help"),
                [
                    (t("帮助文档", "Documentation"), lambda: self.help("docs")),
                    (t("开源许可", "Licenses"), lambda: self.help("license")),
                    (t("关于 VirtLab", "About VirtLab"), lambda: self.settings("about")),
                ],
            ),
        ]

    def training_action(self, method):
        if self.mode != "training":
            self.switch("training")
        if self.mode == "training":
            getattr(self.page, method)()

    def skills_menu(self):
        lib = SkillLibrary(self.project.root / "skills")
        entries = []
        for s in lib.list():

            def run(s=s):
                state = self.project.state()
                policy = lib.resolve(
                    s["name"],
                    s["version"],
                    robot=(state["robot"] or {}).get("kind", "panda"),
                    observations=state["protocol"]["observations"],
                )
                self.run_debug(policy=policy.as_dict(), play=True)

            entries.append((s["name"] + " · " + s["version"][:10], run))
        popup(
            self,
            entries + [(self.t("发布技能…", "Publish Skill…"), lambda: self.training_action("publish"))],
        )

    def load_policy(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("加载策略", "Load Policy"), str(self.project.root), "VirtLab (*.json *.pt)"
        )
        if not path:
            return
        try:
            if Path(path).suffix.lower() == ".pt":
                from .weights import open_weights

                policy = open_weights(self, path)
                if policy is None:
                    return
            else:
                policy = path
            self.run_debug(policy=policy, play=True)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            self.message(str(exc))

    def rules(self):
        from .rules import Rules

        if self.modal(Rules(self)) == QDialog.Accepted and not self.recording:
            self.refresh()

    def view_tool(self, action):
        if self.mode in ("scene", "debug"):
            self.page.center.tool(action)

    def toggle_dock(self, key):
        target = getattr(self.page, key)
        self.ui[key + "_hidden"] = not target.isHidden()
        self.ui["active_dock"] = key
        if self.chat and (key == "right" or self.width() < 1020):
            self.toggle_agent()
        else:
            self.layout_docks()

    def reset_layout(self):
        for key in ("left_hidden", "right_hidden", "active_dock", "assets_fold"):
            self.ui.pop(key, None)
        self.ui.update(hidden=[], agent=False)
        self.rebuild()

    def help(self, topic):
        from . import __file__ as origin

        root = Path(origin).parent
        dialog = QDialog(self)
        dialog.setWindowTitle("VirtLab")
        dialog.resize(780, 560)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        if topic == "license":
            browser.setPlainText(
                "\n\n".join(
                    f"{p.name}\n{p.read_text(encoding='utf-8')}"
                    for p in [
                        root / "LICENSE.lucide",
                        root / "LICENSE.noto",
                        root.parent / "models/panda/LICENSE",
                        root.parent / "models/go2/LICENSE",
                        root.parent / "models/go2/LICENSE.menagerie",
                        root / "NOTICE.txt",
                    ]
                    if p.is_file()
                )
            )
        else:
            path = root / ("help.en.md" if self.prefs["lang"] == "en" else "help.md")
            browser.setMarkdown(path.read_text(encoding="utf-8"))
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _focus_named_control(self, name):
        if not name:
            return False
        widget = self.centralWidget().findChild(QWidget, name)
        if widget is None or not widget.isVisible() or not widget.isEnabled():
            return False
        widget.setFocus()
        return True

    def modal(self, dialog):
        self.overlay = overlay = QWidget(self)
        overlay.setObjectName("modalShade")
        overlay.setGeometry(self.rect())
        old = self.focusWidget()
        name = old.objectName() if old else ""
        overlay.show()
        self.active_dialog = dialog
        try:
            dialog.move(self.mapToGlobal(self.rect().center()) - dialog.rect().center())
            return dialog.exec()
        finally:
            self.active_dialog = None
            overlay.deleteLater()
            self.overlay = None
            from shiboken6 import isValid

            if old and isValid(old) and old.isVisible():
                old.setFocus()
            elif not self._focus_named_control(name):
                (self.chat.input if self.chat else self.page.center).setFocus()
            dialog.deleteLater()

    def settings(self, category="appearance"):
        from .settings import Settings

        self.modal(Settings(self, category))

    def import_dialog(self, model="go2"):
        if not self.can_change_project():
            return
        from .import_dialog import ImportDialog

        self.set_playing(False)
        if self.mode != "scene":
            self.switch("scene")
        if self.modal(ImportDialog(self, model)) == QDialog.Accepted:
            self.after_edit()

    def asset(self, key):
        if key == "go2":
            return self.import_dialog()
        if key == "panda" and (previous := self.project.state()["robot"]):
            from .import_dialog import reveal_robot

            self.project.set_robot()
            reveal_robot(self.ui, previous, panda=True)
            self.after_edit()
        if not self.other_robot:
            self.select(key)

    def asset_menu(self):
        items = [
            (self.t("导入机器人…", "Import Robot…"), self.import_dialog),
            ("Panda", lambda: self.import_dialog("panda")),
            (self.t("添加方块", "Add Cube"), self.add_box),
        ]
        for key, manifest in self.prefs.get("extensions", {}).items():
            if self.prefs["plugins"].get(key, {}).get("enabled"):

                def use(m=manifest):
                    if m["type"] == "box":
                        self.add_box(m["config"])
                    else:
                        try:
                            job = jobs.submit(self.project, **m["config"])
                        except (ValueError, RuntimeError, OSError) as exc:
                            self.message(str(exc))
                            return
                        self.ui["job"] = job
                        self.switch("training")

                items.append((manifest["name"], use))
        popup(self, items)

    def add_box(self, options=None):
        if not self.can_change_project():
            return
        if self.mode != "scene":
            self.switch("scene")
        if self.other_robot:
            self.message(self.t("请先返回 Panda 实验台。", "Return to the Panda bench first."))
            return
        changes = propose(self.project, "scene", "添加方块")["args"]["changes"]
        k = next(iter(changes))
        while k in self.scene:
            k = "cube" + str(int(k[4:]) + 1)
        obj = next(iter(changes.values()))
        obj.update(options or {})
        self.edit(k, obj)

    def delete_object(self):
        if self.mode == "scene" and self.selection in self.scene:
            self.edit(self.selection, None)

    def preview_edit(self, changes, base):
        stale = self.t("场景已更新，请重新生成建议。", "Scene changed. Request a fresh proposal.")
        try:
            if type(base) is not int:
                raise Conflict(stale)
            plan = self.project.preview(changes, actor="modeler", base=base)
        except Conflict:
            self.message(stale)
            return
        except (ValueError, TypeError, KeyError) as exc:
            self.message(str(exc))
            return
        if self.mode != "scene" or self.other_robot:
            self.message(self.t("请先返回 Panda 实验台。", "Return to the Panda bench first."))
            return
        if plan["conflicts"] or plan["errors"]:
            self.message("\n".join(plan["conflicts"] + plan["errors"]))
            return
        if not plan["diff"]:
            self.notice(self.t("场景已是当前设置", "No changes"))
            return
        preview = "\n".join(f"{path}    {old} → {new}" for path, old, new in plan["diff"])
        if "bin" in changes and "size" in changes["bin"]:
            preview += self.t(
                "\n碰撞形状随盒底和四面侧壁同步更新。",
                "\nCollision geometry follows the base and all four walls.",
            )
        trial = self.media.world(plan["state"])
        original_scene = self.scene
        try:
            self.scene = plan["state"]["scene"]
            self.page.center.display(trial.model, trial.frame())
            commit = QMessageBox.question(self, self.t("预览修改", "Preview Changes"), preview)
        finally:
            self.scene = original_scene
            self.page.draw()
        if commit == QMessageBox.Yes:
            try:
                self.project.edit(changes, actor="modeler", base=base)
            except Conflict:
                self.message(stale)
                self.refresh()
                return
            self.after_edit()

    def edit(self, key, patch):
        if self.mode != "scene":
            self.notice(self.t("请在场景工作区修改下一次运行的场景", "Edit the next run in Scene"))
            return
        translation = (
            key in ("cube", "bin")
            and patch is not None
            and set(patch) == {"position"}
            and not self.other_robot
            and not self.model_error
        )
        try:
            self.project.edit(
                {key: patch},
                base=self.state["revision"],
                _editor_world=self.world if translation else None,
            )
        except ValueError as exc:
            self.message(str(exc))
            self.refresh()
            return
        target = "base" if key == "panda" and self.selection == "base" else key
        self.ui["scene_selection"] = target if patch else "bin"
        if translation and self.media.reposition(self.world, self.state, self.project.state(), key):
            self.ui.update(debug=None, debug_time=0.0)
            self.prepare()
            view = self.page.center
            view.measurements.clear()
            view.sync_positions()
            if self.page.inspector.key == target:
                self.page.inspector.sync_position()
                self.page.draw()
                if self.chat:
                    self.chat.refresh()
            else:
                self.select(target)
            return
        self.after_edit()

    def after_edit(self):
        self.ui.update(debug=None, debug_time=0.0)
        self.switch("scene")

    def history(self):
        if not self.can_change_project():
            return
        records = self.project.history()[::-1]
        opts = [f"v{r['id']}   {r['created'][:19]}    {r['author']}" for r in records]
        selected, ok = QInputDialog.getItem(
            self,
            self.t("版本记录", "Revision History"),
            self.t("恢复场景", "Restore scene"),
            opts,
            0,
            False,
        )
        if ok:
            self.project.restore_scene(records[opts.index(selected)]["id"])
            self.after_edit()

    def undo(self):
        if self.can_change_project() and self.project.navigate_scene("undo") is not None:
            self.after_edit()

    def redo(self):
        if self.can_change_project() and self.project.navigate_scene("redo") is not None:
            self.after_edit()

    def run_history(self):
        if not self.can_change_project():
            return
        rows = self.project.runs()[::-1]
        names = [f"{r['id']}   {r['kind']}    {r['result'].get('reason', '')}" for r in rows]
        if not names:
            return
        name, ok = QInputDialog.getItem(
            self, self.t("运行记录", "Run History"), self.t("回放", "Replay"), names, 0, False
        )
        if ok:
            self.ui.update(debug=rows[names.index(name)]["id"], debug_time=0.0)
            self.switch("debug")

    def new_project(self):
        if not self.can_change_project():
            return
        name, ok = QInputDialog.getText(
            self, self.t("新建项目", "New Project"), self.t("项目名称", "Project name")
        )
        if not ok:
            return
        name = name.strip()
        if not name or Path(name).name != name or name in (".", ".."):
            self.message(self.t("项目名称不能为空或包含路径", "Enter a project name without a path."))
            return
        root = Path(self.prefs["project_dir"]).expanduser() / name
        if root.exists() or root.is_symlink():
            self.message(
                self.t("同名目录已存在，请另取项目名称。", "Folder already exists. Choose another name.")
            )
            return
        self.set_project(Project.create(root, name, simulation=self.new_simulation))

    def open_project(self):
        if not self.can_change_project():
            return
        path = QFileDialog.getExistingDirectory(
            self, self.t("打开项目", "Open Project"), str(self.project.root.parent)
        )
        if path:
            self.set_project(Project(path))

    def pack(self, full=False):
        rid = None
        job = None
        if full:
            options = [r["id"] for r in reversed(self.project.runs())] + [
                j["id"] for j in jobs.jobs(self.project)
            ]
            if not options:
                self.message(self.t("尚无实验", "No experiments"))
                return
            key, ok = QInputDialog.getItem(
                self,
                self.t("完整实验包", "Experiment"),
                self.t(
                    "选择运行或训练任务\n运行包含上游记录和可用的训练输入。"
                    "\n任务包含所用示范、可用检查点及该任务的正式评测。",
                    "Choose a run or training job.\nRuns include their parents and available training inputs."
                    "\nJobs include their demonstrations, available checkpoints and formal evaluations.",
                ),
                options,
                0,
                False,
            )
            if not ok:
                return
            if key.startswith(("BC_", "PPO_")):
                job = key
            else:
                rid = key
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.t("导出", "Export"),
            str(self.project.root.parent / (self.project.name + ".vlab")),
            "VirtLab (*.vlab)",
        )
        if path:
            include = False
            if any(self.project.state(rev["id"])["robot"] for rev in self.project.history()):
                include = (
                    QMessageBox.question(
                        self,
                        "VirtLab",
                        self.t("包含有权分享的模型文件？", "Include model files you may share?"),
                    )
                    == QMessageBox.Yes
                )
            archive.export(self.project, path, run=rid, job=job, include_assets=include)
            self.notice(path)

    def unpack(self):
        if not self.can_change_project():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("导入项目包", "Import Bundle"), "", "VirtLab (*.vlab *.zip)"
        )
        if not path:
            return
        folder = QFileDialog.getExistingDirectory(self, self.t("选择空目录", "Empty directory"))
        if folder:
            p = archive.unpack(path, folder)
            info = archive.capabilities(p)
            if info["missing"]:
                from ..access import Access
                from ..dependencies import restore_builtin

                for dep in info["missing"]:
                    try:
                        restore_builtin(p, dep, Access(p, self.prefs["plugins"]))
                    except (OSError, ValueError):
                        continue
                info = archive.capabilities(p)
            self.message(self.recovery_summary(info))
            self.set_project(p)

    def recovery_summary(self, info):
        t = self.t
        parts = [t("已验证项目包", "Bundle verified")]
        if info["missing"]:
            parts.append(t("以下模型需要重新导入", "Reimport these models"))
            parts.extend(d["name"] for d in info["missing"])
        rows = info["runs"]
        if rows:
            count = sum(r["playback"] for r in rows)
            branches = sum(r["branch"] for r in rows)
            parts.append(
                t(
                    f"可回放 {count}/{len(rows)} 条，可分支 {branches} 条",
                    f"Replayable runs {count}/{len(rows)} · Branchable runs {branches}",
                )
            )
        unavailable = [r["id"] for r in rows if r.get("training_available") is False]
        if unavailable:
            parts.append(t("以下策略记录未附原训练任务", "Original training job unavailable for"))
            parts.append(", ".join(unavailable[:8]) + (" …" if len(unavailable) > 8 else ""))
        if info["resume"]:
            parts.append(
                t("可从检查点续训", "Resumable from checkpoints") + " · " + ", ".join(info["resume"])
            )
        if info.get("retry"):
            parts.append(t("可从头重试", "Can retry from the start") + " · " + ", ".join(info["retry"]))
        for item in info.get("resume_blocked", ()):
            parts.append(t("无法续训", "Cannot resume") + f" · {item['id']} · {item['reason']}")
        return "\n".join(parts)
