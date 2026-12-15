"""Presentation-only studio for the two bundled Go2 models. Source assets stay intact."""

from xml.etree import ElementTree as ET

# Camera looks at (0.01, -0.005, 0.175), azimuth 225°, elevation −17°, distance 1.4 m.
_STUDIO = """
<mujoco>
  <visual>
    <headlight ambient=".275 .275 .29" diffuse=".30 .30 .30" specular=".04 .04 .04"/>
    <quality offsamples="4" shadowsize="2048"/>
    <global offwidth="1600" offheight="1200" fovy="27" azimuth="225" elevation="-17"/>
    <map znear=".01" zfar="12" shadowscale="1.3" shadowclip=".84" fogstart=".47" fogend="2.45"/>
    <rgba haze=".39 .40 .44 1" fog=".28 .29 .32 1"/>
  </visual>
  <statistic center=".01 -.005 .175" extent="1.0"/>
  <asset>
    <texture type="skybox" builtin="gradient" width="256" height="1536"
             rgb1=".26 .27 .29" rgb2=".38 .39 .42"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" width="256" height="256"
             rgb1=".51 .52 .54" rgb2=".51 .52 .54" markrgb=".82 .83 .85"/>
    <material name="ground" texture="grid" texrepeat="10 10" texuniform="true"
              specular=".07" shininess=".15"/>
    <material name="joint" rgba=".12 .12 .13 1" specular=".28" shininess=".58"/>
    <material name="hip" rgba=".28 .28 .30 1" specular=".36" shininess=".59"/>
    <material name="thigh" rgba=".74 .75 .78 1" specular=".56" shininess=".25"/>
    <material name="shin" rgba=".62 .63 .65 1" specular=".68" shininess=".29"/>
  </asset>
  <worldbody>
    <camera name="viewport" fovy="27" pos=".95669341 .94169341 .58432039"
            xyaxes="-.70710678 .70710678 0 -.20673802 -.20673802 .95630476"/>
    <light directional="true" pos=".24 .42 2" dir="-.24 -.42 -1"
           diffuse=".17 .17 .17" specular=".68 .68 .68"/>
    <light directional="true" pos=".12 .67 1.78" dir="-.12 -.67 -.78"
           diffuse=".10 .10 .10" specular=".58 .58 .58" castshadow="false"/>
    <light directional="true" pos="-.53 -.48 1.39" dir=".53 .48 -.39"
           diffuse=".24 .24 .24" specular=".90 .90 .90" castshadow="false"/>
    <light directional="true" pos=".95 -.42 1.78" dir="-.95 .42 -.78"
           diffuse=".19 .19 .19" specular=".72 .72 .72" castshadow="false"/>
  </worldbody>
</mujoco>
"""


def go2_studio(root: ET.Element, floor: ET.Element) -> None:
    for material in root.findall("asset/material"):
        name = material.get("name")
        rgba, specular, shine = {
            "black": (".09 .09 .10 1", ".22", ".40"),
            "gray": (".38 .38 .41 1", ".50", ".48"),
            "metal": (".75 .76 .79 1", ".63", ".32"),
            "white": (".86 .86 .87 1", ".65", ".46"),
        }[name]
        material.attrib.update(rgba=rgba, specular=specular, shininess=shine)
    for geom in root.iter("geom"):
        part = geom.get("mesh", "").replace("_mirror", "")
        material = {
            "hip_0": "joint",
            "hip_1": "metal",
            "thigh_0": "thigh",
            "thigh_1": "hip",
            "calf_0": "shin",
        }.get(part)
        if material:
            geom.set("material", material)
    floor.attrib.pop("rgba")
    floor.set("material", "ground")
    root.extend(ET.fromstring(_STUDIO))
