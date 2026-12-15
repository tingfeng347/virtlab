"""Generate transparent asset browser previews by rendering the actual meshes."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from virtlab.physics import PandaWorld
from virtlab.robots import RobotSession, builtin

CAMERA = """<mujoco><worldbody>
<geom type="box" size=".08 .08 .072" rgba=".55 .57 .6 1"/>
<geom type="box" size=".078 .078 .07" pos="-.01 0 0" rgba=".7 .72 .75 1"/>
<geom type="cylinder" size=".061 .045" pos="0 -.101 0" euler="90 0 0" rgba=".14 .14 .15 1"/>
<geom type="cylinder" size=".054 .006" pos="0 -.148 0" euler="90 0 0" rgba=".25 .25 .25 1"/>
<geom type="sphere" size=".046" pos="0 -.13 0" rgba=".09 .06 .13 1"/>
<geom type="cylinder" size=".023 .04" pos="0 0 -.09" rgba=".2 .21 .22 1"/>
<geom type="box" size=".055 .04 .01" pos="0 0 -.13" rgba=".15 .16 .18 1"/>
</worldbody></mujoco>"""


def render(key, m, d, target, distance, az, el, filter_geom):
    m.vis.global_.fovy = 30
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 480
    m.vis.map.znear = 0.001
    camera = mj.MjvCamera()
    camera.lookat[:] = target
    camera.distance = distance
    camera.azimuth = az
    camera.elevation = el
    with mj.Renderer(m, 400, 580) as r:
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        r.update_scene(d, camera=camera, scene_option=opt)
        for geom in r.scene.geoms[: r.scene.ngeom]:
            if geom.objid >= 0 and not filter_geom(m.body(m.geom_bodyid[geom.objid]).name):
                geom.pos[:] = [-200, 0, 0]
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 0
        color = r.render()
        r.enable_segmentation_rendering()
        mask = r.render()[:, :, 0] >= 0
    image = Image.fromarray(np.dstack([color, mask.astype(np.uint8) * 255]))
    box = image.getbbox()
    assert box and min(box) > 0 and box[2] < 580 and box[3] < 400, (key, box)
    image = image.crop(box)
    image.thumbnail((300, 202), Image.Resampling.LANCZOS)
    image.save(Path(__file__).resolve().parents[1] / "virtlab" / "desktop" / "thumbs" / (key + ".png"))


def main():
    w = PandaWorld()
    for i in range(210):
        w.step(w.expert())
    m, d = w.model, w.data
    render(
        "panda",
        m,
        d,
        [0.18, 0, 0.35],
        1.85,
        114,
        -12,
        lambda k: k not in ("world", "cube", "spare", "table", "bin"),
    )
    render("table", m, d, [0.29, -0.06, -0.37], 2.65, 112, -18, lambda k: k == "table")
    render("bin", m, d, [0.53, -0.22, 0.05], 0.52, 120, -20, lambda k: k == "bin")
    render("cube", m, d, d.body("cube").xpos, 0.16, 120, -24, lambda k: k == "cube")
    go = RobotSession(builtin("go2"))
    go.step(2.5)
    render("go2", go.model, go.data, [0, 0, 0.17], 1.55, 225, -14, lambda k: k != "world")
    m = mj.MjModel.from_xml_string(CAMERA)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    render("camera", m, d, [0, -0.04, -0.02], 0.75, 50, -18, lambda k: True)


if __name__ == "__main__":
    main()
