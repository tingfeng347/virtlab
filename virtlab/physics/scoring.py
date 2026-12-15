"""Independent, contact-aware evaluation. No access to the learning objective."""

from dataclasses import dataclass

import numpy as np

from .model import BIN_FLOOR, BIN_WALL

LEFT, RIGHT, COLLISION, FLOOR, BOTH = 1, 2, 4, 8, 128


def contact_flags(model):
    """Precompute a pair table so the native loop can retain sub-frame events."""
    flags = np.zeros((model.ngeom, model.ngeom), dtype=np.uint8)
    cube = model.geom("cube").id
    floor = model.geom("bin_floor").id
    sides = np.flatnonzero(model.geom_bodyid == model.body("bin").id)
    sides = sides[sides != floor]
    for part, flag in (("left_finger", LEFT), ("right_finger", RIGHT), ("hand", 0)):
        geoms = np.flatnonzero(model.geom_bodyid == model.body(part).id)
        flags[geoms, cube] = flag
        flags[np.ix_(geoms, sides)] = COLLISION
    flags[sides, cube] = COLLISION
    flags[floor, cube] = FLOOR
    return flags | flags.T


@dataclass
class Evaluation:
    initial_z: float
    peak_height: float = 0.0
    lifted: bool = False
    released: bool = False
    release_valid: bool = False
    inside: bool = False
    stable: float = 0.0
    collision: bool = False
    position_error: float = 0.0
    touch: bool = False
    energy: float = 0.0
    completion_time: float | None = None

    def update(
        self,
        *,
        height,
        events,
        gap,
        inside,
        speed,
        error,
        work,
        dt,
        time,
        stable_time,
        release_in_bin=True,
    ):
        self.energy += work
        self.collision |= bool(events & COLLISION)
        self.touch |= bool(events & BOTH)
        self.peak_height = max(self.peak_height, height - self.initial_z)
        if events & BOTH and height - self.initial_z >= 0.05:
            self.lifted = True
            if release_in_bin:
                self.released = self.release_valid = False
        # Freeze the first release after a qualifying lift. An open gripper
        # above a falling cube must not turn into a second release at landing.
        if self.lifted and not self.released and gap > 0.047 and not events & (LEFT | RIGHT):
            self.released = True
            self.release_valid = bool(inside or not release_in_bin)
        self.inside = bool(inside)
        self.position_error = float(error)
        if (
            self.lifted
            and self.release_valid
            and self.inside
            and events & FLOOR
            and not events & (LEFT | RIGHT)
            and speed < 0.012
            and not self.collision
        ):
            self.stable += dt
            if self.stable + 1e-9 >= stable_time and self.completion_time is None:
                self.completion_time = time
        else:
            self.stable = 0.0
            self.completion_time = None

    def score(self, timeout):
        if self.collision:
            reason = "rim_collision"
        elif not self.touch:
            reason = "no_grasp"
        elif not self.lifted:
            reason = "not_lifted"
        elif not self.released:
            reason = "not_released"
        elif not self.inside:
            reason = "outside_bin"
        elif not self.release_valid:
            reason = "early_release"
        elif self.completion_time is None:
            reason = "unstable"
        elif self.completion_time > timeout + 1e-9:
            reason = "timeout"
        else:
            reason = "success"
        # release_valid is checkpoint memory. Keep the public score schema
        # compatible with existing runs and report a distinct failure reason.
        result = dict(vars(self), success=reason == "success", reason=reason)
        del result["release_valid"]
        return result


def location(data, half_cube, half_bin):
    """Containment of the complete oriented block in the bin's local frame."""
    cube, box = data.body("cube"), data.body("bin")
    world_to_box = box.xmat.reshape(3, 3).T
    relative = world_to_box @ (cube.xpos - box.xpos)
    extent = abs(world_to_box @ cube.xmat.reshape(3, 3)) @ half_cube
    inside = (
        np.all(abs(relative[:2]) + extent[:2] <= half_bin[:2] - BIN_WALL + 1e-5)
        and relative[2] + extent[2] <= half_bin[2] + 1e-5
        and relative[2] - extent[2] >= -half_bin[2] + BIN_FLOOR - 0.003
    )
    return inside, np.linalg.norm(relative[:2])
