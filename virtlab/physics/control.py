"""Reference controller using only the authorised sensor estimates."""


def _smooth(t: float, start: float, end: float) -> float:
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def expert_action(obs: dict, pick_offset=(0.0, 0.0), place_offset=(0.0, 0.0)) -> list[float]:
    """Return absolute tool centre XYZ and commanded finger gap in metres."""
    t = obs["time"]
    x, y, z = obs["pick"]
    bx, by, bz = obs["place"]
    x, y = x + pick_offset[0], y + pick_offset[1]
    bx, by = bx + place_offset[0], by + place_offset[1]
    traverse = _smooth(t, 4.1, 5.9)
    descend = _smooth(t, 0.45, 2.15)
    lift = _smooth(t, 3.05, 4.20)
    lower = _smooth(t, 5.98, 6.88)
    retreat = _smooth(t, 7.65, 9.0)
    close = _smooth(t, 2.45, 2.75)
    release = _smooth(t, 7.08, 7.36)
    height = z + 0.155 * (1.0 - descend) + 0.19 * lift
    height += (bz + 0.012 - z - 0.19) * (lower - retreat)
    return [x + (bx - x) * traverse, y + (by - y) * traverse, height,
            0.075 * (1.0 - close + release)]
