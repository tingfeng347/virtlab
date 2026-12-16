"""The comparator must isolate source trees and pinpoint output changes."""

import json

import pytest

from scripts import check_compatibility as check


def test_first_changed_sample_and_missing_output(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for folder, position in ((old, 0.4), (new, 0.41)):
        folder.mkdir()
        (folder / "frames.json").write_text(json.dumps([{}, {"joints": [0, position]}]))
    (old / "policy.json").write_text("{}")
    result = check._compare(old, new)
    assert not result["passed"]
    frames, policy = result["differences"]
    assert frames["field"] == "$[1].joints[1]"
    assert frames["current_sha256"] == check._sha(new / "frames.json")
    assert policy["file"] == "policy.json" and policy["current_sha256"] is None
    assert check._first(0.0, -0.0) == check._first(1, 1.0) == "$"
    assert check._first({"a": [0]}, {"a": [0, 1]}) == "$.a[1]"


def test_isolated_failure_reports_stage_without_paths_or_writes(tmp_path, monkeypatch, capsys):
    old = tmp_path / "other tree"
    package = old / "virtlab"
    package.mkdir(parents=True)
    # Device detection launches a grandchild without the worker's -I/-B flags.
    (old / "probe.py").write_text(
        "import sys\nassert sys.flags.no_user_site and sys.dont_write_bytecode"
    )
    (package / "__init__.py").write_text(
        "import sys, subprocess\nassert sys.flags.isolated and sys.dont_write_bytecode\n"
        'subprocess.run([sys.executable, "-c", "import probe"], check=True)\n'
        'raise RuntimeError("baseline marker " + __file__)\n'
    )
    monkeypatch.setenv("PYTHONPATH", str(check.ROOT))
    out = tmp_path / "report.json"
    assert check.main(["--baseline", str(old), "--out", str(out)]) == 1
    assert "baseline marker" in capsys.readouterr().err
    report = json.loads(out.read_bytes())
    assert not report["passed"] and report["failure"]["side"] == "baseline"
    assert report["failure"]["step"] == "load" and str(tmp_path) not in json.dumps(report)
    assert not list(old.rglob("__pycache__"))


def test_reject_same_tree_invalid_device_or_overwrite(tmp_path):
    old = tmp_path / "baseline"
    (old / "virtlab").mkdir(parents=True)
    (old / "virtlab/__init__.py").touch()
    existing = tmp_path / "existing"
    existing.write_text("keep")
    for args in (
        ["--baseline", str(check.ROOT)],
        ["--baseline", str(old), "--device", "auto"],
        ["--baseline", str(old), "--out", str(old / "result.json")],
        ["--baseline", str(old), "--out", str(existing)],
    ):
        with pytest.raises(SystemExit) as exc:
            check.main(args)
        assert exc.value.code == 2
    assert existing.read_text() == "keep" and not (old / "result.json").exists()
