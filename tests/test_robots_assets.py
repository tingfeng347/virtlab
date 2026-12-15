from pathlib import Path

import pytest

from virtlab.robots._assets import Source, builtin


def test_dependency_copy_is_complete_portable_and_idempotent(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "robot.xml").write_text('<mujoco><include file="body.xml"/></mujoco>')
    (src / "body.xml").write_text("""<mujocoinclude>
        <compiler meshdir="meshes"/>
        <asset><mesh file="tetra.obj"/></asset>
        <worldbody><geom type="mesh" mesh="tetra"/></worldbody>
    </mujocoinclude>""")
    (src / "meshes").mkdir()
    (src / "meshes/tetra.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    )
    (src / "unrelated.env").write_text("SECRET")
    source = Source.read(src / "robot.xml")
    pkg = source.pack(tmp_path / "pkg")
    assert source.pack(tmp_path / "pkg") == pkg
    assert not (pkg.parent / "unrelated.env").exists()
    src.rename(tmp_path / "moved")
    loaded = Source.read(pkg)
    assert loaded.digest == source.digest
    assert loaded.compile().nmesh == 1
    (pkg.parent / "meshes/tetra.obj").write_text("damaged")
    with pytest.raises(ValueError, match="integrity"):
        source.pack(tmp_path / "pkg")


@pytest.mark.parametrize(
    "body, error",
    [
        ('<include file="../escape.xml"/>', PermissionError),
        ('<asset><mesh file="/tmp/escape.obj"/></asset>', PermissionError),
        ('<asset><mesh file="https://example.org/arm.obj"/></asset>', PermissionError),
        ('<asset><mesh file="private.key"/></asset>', ValueError),
        ('<asset><mesh file=".hidden.obj"/></asset>', PermissionError),
        ('<compiler meshdir="../shared"/>', PermissionError),
        ('<extension><plugin plugin="other"/></extension>', PermissionError),
        ('<include file="robot.xml"/>', ValueError),
        ('<asset><model file="other.xml"/></asset>', PermissionError),
    ],
)
def test_external_references_are_never_handed_to_mujoco(tmp_path, body, error):
    model = tmp_path / "robot.xml"
    model.write_text(f"<mujoco>{body}</mujoco>")
    with pytest.raises(error):
        Source.read(model)


def test_checks_access_for_each_dependency_and_does_not_follow_links(tmp_path):
    model = tmp_path / "robot.xml"
    model.write_text('<mujoco><include file="part.xml"/></mujoco>')
    module = tmp_path / "part.xml"
    module.write_text("<mujoco/>")
    with pytest.raises(PermissionError, match="part.xml"):
        Source.read(model, guard=lambda path: path.name == "robot.xml")
    source = Source.read(model, guard=lambda path: True)
    assert len(source.files) == 2
    with pytest.raises(PermissionError):
        Source.read(model, guard=lambda path: False)
    target = tmp_path / "actual.xml"
    module.rename(target)
    try:
        module.symlink_to(target)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(PermissionError):
        Source.read(model)


def test_rejects_entities_undeclared_extensions_and_unknown_builtin(tmp_path):
    model = tmp_path / "robot.xml"
    model.write_text('<!DOCTYPE x [<!ENTITY a "boom">]><mujoco model="&a;"/>')
    with pytest.raises(ValueError, match="DTD"):
        Source.read(model)
    with pytest.raises(ValueError):
        Source.read(Path("asset.blend"))
    with pytest.raises(ValueError):
        builtin("../go2")
