"""Metric tabletop scene. Positions refer to object centres, except for the robot base."""


def default_scene() -> dict:
    """Return an editable copy. Dimensions in metres, rotations in XYZ degrees."""

    def item(kind, name, position, size, color, *, fixed=True, mass=1.0, friction=0.6, roughness=0.5):
        return {
            "kind": kind,
            "name": name,
            "position": list(position),
            "rotation": [0.0, 0.0, 0.0],
            "size": list(size),
            "color": color,
            "fixed": fixed,
            "mass": mass,
            "friction": friction,
            "roughness": roughness,
        }

    return {
        "panda": item("robot", "Panda", (0, 0, 0), (0.18, 0.18, 0.85), "#F4F4F5", mass=17.0),
        "table": item(
            "table",
            "工作台",
            (0.29, -0.06, -0.018),
            (0.96, 0.68, 0.036),
            "#BDBFC4",
            mass=32.0,
            roughness=0.32,
        ),
        "cube": item(
            "box", "方块_01", (0.39, 0.0, 0.02), (0.04, 0.04, 0.04), "#F67813", fixed=False, mass=0.08
        ),
        "spare": item(
            "box", "方块_02", (0.16, -0.23, 0.02), (0.04, 0.04, 0.04), "#619393", fixed=False, mass=0.08
        ),
        "bin": item("bin", "收纳盒", (0.53, -0.22, 0.05), (0.24, 0.18, 0.10), "#697F9F", mass=0.42),
        "camera": item("camera", "相机_01", (0.46, -0.36, 0.69), (0.05, 0.05, 0.05), "#303338"),
    }
