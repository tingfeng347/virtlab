"""Typed tools shared by the offline assistant, desktop and external JSON-line clients."""

from __future__ import annotations

import json
import re
import sys
from urllib import parse, request

from . import jobs
from .project import OBSERVATIONS
from .storage import encode


def propose(project, workspace, message, context=None):
    """Offline command interpreter. Nothing in this function changes project data."""
    context = context or {}
    text = message.strip().lower()

    def result(zh, en, tool=None, **args):
        return dict(zh=zh, en=en, tool=tool, args=args)

    if workspace == "scene":
        state = project.state()
        scene = state["scene"]
        if re.search("加宽|变宽|拓宽|宽度|widen|wider|width", text):
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(mm|cm|毫米|厘米|公分|m|米)?", text)
            delta = float(m[1]) if m else 4.0
            delta *= {"mm": 0.001, "毫米": 0.001, "米": 1.0, "m": 1.0}.get(m[2] if m else None, 0.01)
            size = scene["bin"]["size"].copy()
            initial = size[0]
            size[0] = round(delta if re.search("改为|改成|设为|\bto\b", text) else initial + delta, 6)
            changes = {"bin": {"size": size}}
            plan = project.preview(changes, actor="modeler")
            if plan["conflicts"] or plan["errors"]:
                reason = "\n".join([*plan["conflicts"], *plan["errors"]])
                return result("需要人工处理 · " + reason, "Review required · " + reason)
            return result(
                f"宽度从 {initial * 100:g} cm 改为 {size[0] * 100:g} cm，位置不变。",
                f"Width {initial * 100:g} → {size[0] * 100:g} cm. Position unchanged.",
                "edit",
                changes=changes,
                base=state["revision"],
            )
        if re.search("建|搭|创建|添加|generate|create|build|add", text):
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
                n = len(scene) - 3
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
        if workspace == "experiments" and d.get("parent"):
            x, y = d["modification"]["offset"]
            dist = (x * x + y * y) ** 0.5 * 100
            return result(
                f"放置目标相差 {dist:g} cm，分支从 {d['at']:.2f} s 开始。",
                f"Targets differ by {dist:g} cm. Branch starts at {d['at']:.2f} s.",
                "seek",
                run=rid,
                time=d["at"],
            )
        at = context.get("time", 4.2)
        checkpoints = [cp["time"] for cp in run["checkpoints"].values() if cp["time"] <= at - 0.39]
        if checkpoints:
            t = max(checkpoints)
            return result(
                f"可以从 {t:.2f} s 的保存点新建调试分支，保留原始记录。",
                f"Branch at {t:.2f} s and keep the original.",
                "branch",
                run=rid,
                time=t,
            )
    return result("请先选择有保存点的轨迹。", "Select a trajectory with checkpoints.")


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def model_request(url, key="", *, model=None, message=None, timeout=8):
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
    req = request.Request(
        url.rstrip("/") + ("/models" if message is None else "/chat/completions"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": "Bearer " + key} if key else {}),
        },
        data=encode({"model": model, "messages": [{"role": "user", "content": message}]})
        if message is not None
        else None,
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

    def call(self, method, args):
        project = self.project
        if self.role == "robot":
            if method != "observe":
                raise PermissionError(method)
            rid = args["run"]
            row = project.run(rid)
            allowed = set(row["definition"]["state"]["protocol"]["observations"]) & set(OBSERVATIONS)
            keys = set(args.get("keys", allowed))
            if keys - allowed:
                raise PermissionError("Observation denied")
            obs = row["frames"][int(args["index"])]["obs"]
            return {k: obs[k] for k in sorted(keys)}
        if self.role == "modeler":
            if method == "scene":
                return project.state()["scene"]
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
                    n = int(args["iterations"])
                    if not 0 < n <= self.remaining:
                        raise PermissionError("Iteration budget exceeded")
                    j = jobs.submit(
                        project,
                        args["algorithm"],
                        iterations=n,
                        actor="researcher",
                        budget={"seconds": self.seconds, "bytes": 128 * 1024 * 1024},
                    )
                    self.remaining -= n
                    return j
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
