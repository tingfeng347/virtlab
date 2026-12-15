import json

import numpy as np
import pytest

from virtlab.learning import Policy, SkillLibrary, load_policy


def test_skill_versions_are_immutable_and_can_switch(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    a, b = Policy("ppo", np.zeros(2)), Policy("ppo", np.array([0, 1]))
    a.save(tmp_path / "policy.json")
    key = "桌面 / 放入盒子"
    before = library.publish(key, tmp_path / "policy.json")
    pinned = library.resolve(key).as_dict()
    after = library.publish(key, b)
    assert before != after
    assert load_policy(pinned).sha256 == library.resolve(key, before).sha256 == before
    assert library.resolve(key).sha256 == b.sha256
    assert [item["version"] for item in library.list()] == [after, before]
    assert library.publish(key, a) == before
    assert len(library.list()) == 2
    assert library.resolve(key).sha256 == before


def test_skill_checks_and_tamper_detection(tmp_path):
    library = SkillLibrary(tmp_path)
    policy = Policy("ppo", np.zeros(2))
    version = library.publish("place", policy)
    for key in ["robot", "gripper", "frame", "action"]:
        with pytest.raises(ValueError, match=key):
            library.resolve("place", **{key: "wrong"})
    with pytest.raises(PermissionError, match="pick"):
        library.resolve("place", observations=["time", "place"])
    with pytest.raises(ValueError, match="version"):
        library.resolve("place", "../../not-a-policy")
    path = next(tmp_path.glob(f"*/{version}.json"))
    record = json.loads(path.read_text())
    record["policy"]["weights"][0] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        library.resolve("place")
