"""Build the review project from physical rollouts. No fabricated histories or metrics."""

from .project import Project
from .runs import Episode


def populate(project: Project, *, training=False):
    from .learning import randomized_scene

    if project.runs():
        raise ValueError("示例需要空项目")
    for seed in range(1, 9):
        state = project.state()
        if seed != 6:
            state["scene"] = randomized_scene(state["scene"], seed, split="train")
        event = Episode(
            project,
            state=state,
            seed=seed,
            kind="demo",
            interval=1,
            place_offset=(0, 0.10 if seed in (3, 7) else 0),
        )
        event.finish()
        if event.world.score()["success"]:
            project.annotate(f"EP_{seed:03}", selected=True)
    good = Episode(project, seed=0, interval=0.2).finish()
    failure = Episode(project, seed=0, place_offset=(0, -0.094), interval=0.2).finish()
    recovered = Episode.branch(project, failure, 3.8, offset=(0, 0.04)).finish()
    project.put(
        "example",
        dict(
            debug=failure, reference=good, original=failure, branch=recovered, demo="EP_006", guide=True
        ),
    )
    if training:
        from .jobs import submit

        for algorithm, iterations, seed in (("bc", 6, 7), ("ppo", 6, 7), ("ppo", 14, 42)):
            submit(project, algorithm, iterations=iterations, seed=seed, detached=False)
    return project.get("example")
