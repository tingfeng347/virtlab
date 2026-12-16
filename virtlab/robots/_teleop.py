"""Convert Qt key names and a sampled GLFW state into one native action."""

import ctypes as c
from functools import lru_cache

import numpy as np

from virtlab._native import library


@lru_cache(maxsize=1)
def _api():
    runtime = library()
    command = np.ctypeslib.ndpointer(
        dtype=np.float64, shape=(4,), flags=("C_CONTIGUOUS", "WRITEABLE", "ALIGNED")
    )
    runtime.vl_robot_stick.argtypes = [c.c_double]
    runtime.vl_robot_stick.restype = c.c_double
    runtime.vl_robot_grip.argtypes = [command, c.c_int, c.c_int]
    runtime.vl_robot_grip.restype = c.c_int
    runtime.vl_robot_teleop.argtypes = [
        command,
        c.c_int,
        c.c_double,
        c.c_char_p,
        c.c_double,
        c.c_double,
        c.c_double,
        c.c_int,
        c.c_int,
    ]
    runtime.vl_robot_teleop.restype = c.c_int
    return runtime


def stick(value):
    return _api().vl_robot_stick(value)


def grip(command, key):
    if _api().vl_robot_grip(command, command.size, ord(key)):
        raise ValueError("Expected C or V gripper input")


def integrate(command, frequency, held, gamepad):
    keys = "".join(key for key in held if len(key) == 1).encode("ascii", errors="ignore")
    axes = gamepad.axes if gamepad else (0, 0, 0, 0)
    buttons = gamepad.buttons if gamepad else (0, 0)
    if _api().vl_robot_teleop(
        command, command.size, frequency, keys, axes[0], axes[1], axes[3], buttons[0], buttons[1]
    ):
        raise ValueError("Expected finite input and a positive teleoperation frequency")
