"""Compare the original early release and the recovered branch in a fresh UI."""

import pytest

from scripts.check_scoring import formal_branch
from virtlab import archive
from virtlab.access import Preferences
from virtlab.desktop.window import Workbench


@pytest.mark.integration
def test_reopened_branch_keeps_early_release_separate_from_corrected_result(qtbot, tmp_path):
    path = tmp_path / "release.vlab"
    proof = formal_branch(tmp_path, path, [20001])
    clone = archive.unpack(path, tmp_path / "viewer")
    with pytest.raises(PermissionError):
        clone.configure(protocol={"release_in_bin": False}, actor="researcher")
    host = Workbench(clone, {"confirm_exit": False}, Preferences(tmp_path / "prefs"))
    qtbot.addWidget(host)
    host.show()
    assert host.mode == "experiments"
    page = host.page
    assert page.original["id"] == proof["branch"]["parent"]
    assert page.branch["id"] == proof["branch"]["id"]
    host.seek(9.8)
    for col, text, reason in [(1, "失败", "early_release"), (2, "成功", "success")]:
        assert page.cells[1][col].text() == text
        assert page.cells[1][col].toolTip() == reason
        assert page.cells[2][col].text() == "0"
    assert host.close()
