"""Typed tools shared by the offline assistant, desktop and external JSON-line clients."""

from __future__ import annotations

import json
import math
import re
import sys
from threading import Lock
from urllib import parse, request

from . import jobs
from .project import OBSERVATIONS
from .storage import encode

_TRAINING_BYTES = 128 * 1024 * 1024


def _requested_width(text, current):
    """Distinguish an absolute width from an increment. Ambiguous input stays read-only."""
    if re.search(r"不要(?:再)?(?:加宽|改|变)|别加宽|\b(?:don't|do not)\s+(?:widen|change)", text):
        return None
    # If both a source and a target are specified, only the target describes
    # the new dimension. A decimal value with no unit is too easy to misread.
    target = re.split(r"改为|改成|改到|设为|设成|调到|调整至|加宽至|加宽到|缩到|\bto\b", text)
    absolute = len(target) > 1
    value = target[-1] if absolute else text
    measures = re.findall(
        r"(?<![A-Za-z_0-9.+-])([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(毫米|厘米|公分|米|mm|cm|m)(?![a-z])",
        value,
    )
    if len(measures) != 1:
        return None
    number, unit = measures[0]
    amount = float(number) * {"mm": 0.001, "毫米": 0.001, "米": 1.0, "m": 1.0}.get(unit, 0.01)
    if not math.isfinite(amount) or amount <= 0:
        return None
    if absolute:
        return amount
    if re.search(r"窄|减小|减少|收窄|缩小|narrow|reduce|decrease", text):
        return current - amount
    if re.search(r"加宽|变宽|拓宽|增加|增大|widen|wider|increase", text):
        return current + amount
    if re.search(r"设置|宽度为|设定|\bset\b", text):
        return amount
    return None


def _scene_issues(scene, errors):
    zh, en = [], []
    for error in errors:
        overlap = re.fullmatch(r"(\w+) ↔ (\w+) · 包围盒相交 (.+)", error)
        if overlap:
            a, b, details = overlap.groups()
            zh.append(f"{scene[a]['name']} ↔ {scene[b]['name']} · 包围盒相交 {details}")
            en.append(f"{a} ↔ {b} · Bounding boxes overlap by " + details.replace("重叠中心", "center"))
        elif error == "bin · size":
            zh.append("收纳盒的长、宽、高均需大于 2 cm。")
            en.append("Each bin dimension must exceed 2 cm.")
        else:
            zh.append(error)
            en.append(error.replace("场景无法加载", "Cannot load the scene"))
    return "\n".join(zh), "\n".join(en)


def propose(project, workspace, message, context=None):
    """Offline command interpreter. Nothing in this function changes project data."""
    context = context or {}
    text = message.strip().lower()

    def result(zh, en, tool=None, **args):
        return dict(zh=zh, en=en, tool=tool, args=args)

    if workspace == "scene":
        state = project.state()
        scene = state["scene"]
        if re.search(r"宽|窄|widen|wider|width|narrow|how wide", text):
            if re.search(r"方块|桌面|工作台|\b(?:cube|block|table|bench)\b", text) and not re.search(
                r"盒|\b(?:box|bin)\b", text
            ):
                return result(
                    "离线宽度指令只支持收纳盒。其他物体可在属性中修改尺寸。",
                    "Offline width commands apply to the bin. Use Properties for other objects.",
                )
            size = scene["bin"]["size"].copy()
            initial = size[0]
            width = _requested_width(text, initial)
            if width is None or round(width, 6) == initial:
                return result(
                    f"收纳盒当前宽 {initial * 100:g} cm。可输入“加宽 4 厘米”或“宽度设为 28 厘米”。",
                    f"The bin is {initial * 100:g} cm wide. Try “widen by 4 cm” or “set width to 28 cm”.",
                )
            size[0] = round(width, 6)
            changes = {"bin": {"size": size}}
            plan = project.preview(changes, actor="modeler")
            if plan["conflicts"]:
                return result(
                    f"收纳盒尺寸已手动设置，保留当前宽度 {initial * 100:g} cm。可在属性中修改 X 尺寸。",
                    f"Keeping the manually set bin size ({initial * 100:g} cm wide). "
                    "Edit Size X in Properties to adjust it.",
                )
            if plan["errors"]:
                zh, en = _scene_issues(plan["state"]["scene"], plan["errors"])
                return result("未修改收纳盒。请先检查\n" + zh, "Bin unchanged. Please review\n" + en)
            return result(
                f"宽度从 {initial * 100:g} cm 改为 {size[0] * 100:g} cm，位置不变。",
                f"Width {initial * 100:g} → {size[0] * 100:g} cm. Position unchanged.",
                "edit",
                changes=changes,
                base=state["revision"],
            )
        if re.search("检查|诊断|碰撞|质量|惯量|validate|inspect|diagnos|inertia", text):
            from .project import validate

            problems = validate(scene)
            if problems:
                zh, en = _scene_issues(scene, problems)
                return result("场景检查发现问题\n" + zh, "Scene diagnostics\n" + en)
            key = context.get("key") if context.get("key") in scene else "cube"
            obj = scene[key]
            src = state["sources"][key]
            mass = obj["mass"]
            return result(
                f"场景尺寸、物理参数和包围盒检查通过。{obj['name']} 的质量为 {mass:g} kg"
                f"（{'估算' if src['mass'] == 'estimated' else '手动输入'}），"
                f"惯量{'为估算值' if src['inertia'] == 'estimated' else '由用户设置'}。",
                f"Dimensions, physical properties and bounding boxes passed validation. "
                f"{obj['name']} · mass {mass:g} kg ({src['mass']}) · inertia {src['inertia']}.",
            )
        if re.search(r"生成|创建|新建|搭建|添加|建一个|搭一个|\b(?:generate|create|build|add)\b", text):
            from .physics import default_scene

            if re.search("工作台|实验台|bench|table", text):
                changes = {
                    k: {
                        a: v
                        for a, v in item.items()
                        if a != "kind" and f"{k}.{a}" not in state["protected"]
                    }
                    for k, item in default_scene().items()
                }
            else:
                n = 3
                while f"cube{n}" in scene:
                    n += 1
                pos = [0.22 + 0.065 * ((n - 3) % 6), 0.18 - 0.065 * ((n - 3) // 6), 0.02]
                changes = {
                    f"cube{n}": {**default_scene()["cube"], "name": f"方块_{n:02}", "position": pos}
                }
            return result(
                "已生成场景预览，保留手动调整。",
                "Scene preview ready. Manual edits retained.",
                "edit",
                changes=changes,
                base=state["revision"],
            )
        return result(
            "可以说“把盒子加宽 4 厘米”或“添加一个方块”。",
            "Try “widen the bin by 4 cm” or “add a block”.",
        )
    if workspace == "training":
        job = context.get("job")
        if job:
            history = jobs.metrics(project, job)
            if history:
                last = history[-3:]
                rate = sum(m["success_rate"] for m in last) / len(last)
                return result(
                    f"最近 {len(last)} 轮平均成功率为 {rate:.0%}。可以对比上一个检查点。",
                    f"Mean success over {len(last)} iterations was {rate:.0%}.",
                    "compare",
                    job=job,
                )
        return result("还没有训练记录。", "No training records yet.")
    if workspace == "datasets":
        rid = context.get("run")
        if rid:
            start = next(
                (
                    s["start"]
                    for s in project.runs(rid)[0]["labels"].get("segments", [])
                    if s["label"] in ("放置", "Place")
                ),
                None,
            )
            if start is not None:
                return result(
                    f"放置从 {start:.2f} s 开始。",
                    f"Placement starts at {start:.2f} s.",
                    "seek",
                    run=rid,
                    time=start,
                )
        return result("尚未标注放置片段。", "No placement label yet.")
    if rid := context.get("run"):
        run = project.run(rid)
        d = run["definition"]

        def explain(score):
            return {
                "success": ("方块已稳定放入盒内", "the block settled inside the bin"),
                "standing": ("四足支撑并稳定站立", "stood steadily on four feet"),
                "not_standing": ("未达到四足稳定站立要求", "failed the four-foot stand check"),
                "rim_collision": ("碰到了盒沿", "there was rim contact"),
                "no_grasp": ("双指没有同时夹到方块", "the fingers did not grasp the block"),
                "not_lifted": ("未夹起到要求的高度", "the lift was too low"),
                "not_released": ("夹爪没有松开", "the gripper did not release"),
                "early_release": (
                    "方块尚未完全入盒就已松夹",
                    "the gripper opened before the block was fully inside the bin",
                ),
                "outside_bin": ("方块未完全进入盒内", "the block was outside the bin"),
                "unstable": ("方块没有稳定落下", "the block did not settle"),
                "timeout": ("超过限定时间", "the time limit was exceeded"),
            }.get(score.get("reason"), ("未评分", "unscored"))

        reason, english = explain(run["result"])
        if workspace == "experiments":
            other_id = context.get("original") or d.get("parent")
            if not other_id or other_id == rid:
                return result("先选择两条运行记录。", "Choose two runs to compare.")
            original = project.runs(other_id)[0]
            prior, old_en = explain(original["result"])
            if d.get("parent") != other_id:
                return result(
                    f"{other_id} {prior}。{rid} {reason}。", f"{other_id} {old_en}. {rid} {english}."
                )
            if d["modification"].get("manual"):
                return result(
                    f"从 {d['at']:.2f} s 起由人接管。分支{reason}，原始运行{prior}。",
                    f"Manual control starts at {d['at']:.2f} s. In the branch {english}. In the original {old_en}.",
                    "seek",
                    run=rid,
                    original=other_id,
                    time=d["at"],
                )
            x, y = d["modification"]["offset"]
            dist = math.hypot(x, y) * 100
            axis = "X" if x and not y else "Y" if y and not x else "XY"
            return result(
                f"分支把放置点沿 {axis} 轴移动了 {dist:g} cm，{reason}。原始运行{prior}。",
                f"The target moved {dist:g} cm along {axis}. In the branch {english}. In the original {old_en}.",
                "seek",
                run=rid,
                original=other_id,
                time=d["at"],
            )
        at = context.get("time", 4.2)
        checkpoints = [cp["time"] for cp in run["checkpoints"].values() if cp["time"] <= at - 0.39]
        if run["result"].get("reason") == "rim_collision":
            release = next(
                (f for f in run["frames"] if f.get("time", 0) > 4 and f.get("grip", 0) > 0.047), None
            )
            if release and all(k in release["obs"] for k in ("place", "ee")):
                dx, dy = (release["obs"]["ee"][i] - release["obs"]["place"][i] for i in (0, 1))
                cm = 100 * math.hypot(dx, dy)
                reason = f"松开夹爪时，末端距盒子中心约 {cm:.1f} cm，记录里有碰沿接触"
                english = f"Rim contact was recorded. At release the tool was about {cm:.1f} cm from the centre in XY"
        if checkpoints and run["kind"] != "robot":
            t = max(checkpoints)
            return result(
                f"{reason}。可以从 {t:.2f} s 重新试一次。",
                f"{english[:1].upper() + english[1:]}. Branch at {t:.2f} s and keep the original.",
                "branch",
                run=rid,
                time=t,
            )
        return result(
            f"{reason}。此前没有可用的抓放保存点。",
            f"{english[:1].upper() + english[1:]}. No earlier pick-and-place checkpoint.",
        )
    return result("请先选择有保存点的轨迹。", "Select a trajectory with checkpoints.")


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def model_request(url, key="", *, model=None, message=None, system=None, timeout=8):
    parts = parse.urlsplit(url)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or (
            parts.scheme != "https"
            and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1"))
        )
    ):
        raise ValueError("请选择 HTTPS 或本机 HTTP 服务")
    messages = [{"role": "user", "content": message}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    req = request.Request(
        url.rstrip("/") + ("/models" if message is None else "/chat/completions"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": "Bearer " + key} if key else {}),
        },
        data=encode({"model": model, "messages": messages}) if message is not None else None,
    )
    with request.build_opener(_NoRedirect()).open(req, timeout=timeout) as f:
        answer = json.loads(f.read(2**20))
    return (
        [row["id"] for row in answer["data"]]
        if message is None
        else str(answer["choices"][0]["message"]["content"])
    )


class Tools:
    """The launching user chooses the role and budget. Requests cannot escalate them."""

    def __init__(self, project, role, *, writes=False, iterations=0, seconds=600):
        self.project = project
        self.role = role
        self.writes = writes
        self.remaining = iterations
        self.seconds = seconds
        self._submitted = set()
        self._train_lock = Lock()

    def _train(self, args):
        # Only the launching session grants resources. Serialize the check and
        # submission even for clients that call Tools directly from threads.
        with self._train_lock:
            n = args["iterations"]
            if type(n) is not int or not 0 < n <= self.remaining:
                raise PermissionError("Iteration budget exceeded")
            budget = jobs.research_budget(self.project, self._submitted, self.seconds, _TRAINING_BYTES)
            job = jobs.submit(
                self.project, args["algorithm"], iterations=n, actor="researcher", budget=budget
            )
            self.remaining -= n
            self._submitted.add(job)
            return job

    def call(self, method, args):
        project = self.project
        if self.role == "robot":
            if method != "observe":
                raise PermissionError(method)
            rid = args["run"]
            row = project.run(rid)
            # Later grants cannot expose raw channels withheld at capture time.
            obs = row["frames"][int(args["index"])].get("obs", {})
            protocol = row["definition"]["state"]["protocol"]
            allowed = set(OBSERVATIONS).intersection(protocol["observations"], obs)
            keys = set(args.get("keys", allowed))
            if keys - allowed:
                raise PermissionError("Observation denied")
            return {k: obs[k] for k in sorted(keys)}
        if self.role == "modeler":
            if method == "scene":
                return project.state()["scene"]
            if method == "sources":
                return project.state()["sources"]
            if method == "repair":
                from .project import repair, validate

                fixed, estimates = repair(args["scene"])
                return {"scene": fixed, "estimates": estimates, "errors": validate(fixed)}
            if method == "preview":
                preview = project.preview(args["changes"], actor="modeler")
                return {k: v for k, v in preview.items() if k != "state"}
            if self.writes and method == "apply":
                return project.edit(args["changes"], base=int(args["base"]), actor="modeler")
        if self.role == "researcher":
            if method == "experiments":
                return [{"id": r["id"], "result": r["result"]} for r in project.runs()]
            if method == "progress":
                return jobs.metrics(project, args["job"])
            if self.writes:
                if method == "reward":
                    return project.configure(reward=args["reward"], actor="researcher")
                if method == "propose_protocol":
                    return project.propose_protocol(args["patch"])
                if method == "train":
                    return self._train(args)
        raise PermissionError(method)

    def serve(self, stdin=sys.stdin, stdout=sys.stdout):
        for line in stdin:
            ref = None
            try:
                req = json.loads(line)
                ref = req.get("id")
                reply = {"result": self.call(req["method"], req.get("params", {}))}
            except Exception as exc:
                reply = {"error": {"type": type(exc).__name__, "message": str(exc)}}
            print(encode({"id": ref, **reply}).decode(), file=stdout, flush=True)
