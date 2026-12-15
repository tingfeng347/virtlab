"""Optional chat service. Convert suggestions into local, role-scoped proposals."""

from __future__ import annotations

import json
import math

from . import jobs
from .agent import Tools, model_request, propose
from .storage import encode

ROLES = {"scene": "modeler", "debug": "robot"}
ACTIONS = {
    "scene": ("widen_bin", "add_block", "build_bench"),
    "debug": ("check_run",),
    "training": ("compare_checkpoints",),
    "datasets": ("locate_placement",),
    "experiments": ("compare_runs",),
}


def public_context(project, mode, ref):
    """Explicit allow-list. No filenames, true poses, secrets, chat history or raw recordings."""
    facts = {"workspace": mode, "role": ROLES.get(mode, "researcher")}
    if mode == "scene":
        state = project.state()
        facts.update(revision=state["revision"], bin_size_m=state["scene"]["bin"]["size"])
    elif mode == "debug" and ref.get("run"):
        from .runs import nearest

        run = project.run(ref["run"])
        if run["kind"] != "robot":
            i = nearest(run["frames"], ref.get("time", 0.0))
            facts["observations"] = Tools(project, "robot").call(
                "observe", dict(run=ref["run"], index=i)
            )
    elif mode == "training" and ref.get("job"):
        history = jobs.metrics(project, ref["job"])[-3:]
        facts["iterations"] = [
            {k: m[k] for k in ("iteration", "success_rate", "reward", "loss")} for m in history
        ]
    elif mode == "datasets" and ref.get("run"):
        segments = project.runs(ref["run"])[0]["labels"].get("segments", [])
        facts["placement_s"] = [
            [s["start"], s["end"]] for s in segments if s["label"] in ("放置", "Place")
        ]
    elif mode == "experiments":
        for key in ("original", "run"):
            if ref.get(key):
                record = project.runs(ref[key])[0]
                score = record["result"]
                facts[key] = {k: score.get(k) for k in ("success", "reason", "completion_time")}
                if (
                    record["definition"].get("parent") == ref.get("original")
                    and record["kind"] == "branch"
                ):
                    facts["offset_m"] = record["definition"]["modification"]["offset"]
    return facts


def ask(project, mode, ref, context, text, lang, endpoint, key, model):
    """The service may request one action by name. Validate and compute its values locally."""
    allowed = ", ".join(ACTIONS[mode])
    language = "English" if lang == "en" else "Simplified Chinese"
    system = (
        f"You assist with a simulated robotics workspace. Respond in {language}. "
        "Answer in plain text or return a single JSON object to offer a supported action. "
        f"Allowed actions in this workspace are {allowed}. "
        'Use {"action":"name"} or {"action":"widen_bin","cm":4}. '
        "The app verifies proposals locally. Do not claim you executed an action. "
        "Only the following data is available. Do not infer hidden physical state.\n"
        + encode(context).decode()
    )
    answer = model_request(endpoint, key, model=model, message=text, system=system, timeout=25)
    if key:
        answer = answer.replace(key, "••••••")
    try:
        proposal = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        proposal = None
    if not isinstance(proposal, dict) or proposal.get("action") not in ACTIONS[mode]:
        return {"text": answer}
    name = proposal["action"]
    if name == "widen_bin":
        cm = proposal.get("cm")
        if (
            set(proposal) != {"action", "cm"}
            or type(cm) not in (int, float)
            or not math.isfinite(cm)
            or not 0.01 <= cm <= 100
        ):
            raise ValueError("Invalid width suggestion")
        command = f"widen by {cm:g} cm"
    elif set(proposal) != {"action"}:
        raise ValueError("Unexpected action parameters")
    else:
        command = {"add_block": "add block", "build_bench": "build bench"}.get(name, name)
    plan = propose(project, mode, command, ref)
    if mode == "scene" and plan["args"].get("base", context["revision"]) != context["revision"]:
        raise ValueError("The scene has changed. Request a fresh proposal.")
    return {"text": plan[lang], "tool": plan["tool"], "args": plan["args"]}
