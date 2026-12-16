"""Control integration is independent of desktop paint or GLFW polling."""

from types import SimpleNamespace

import numpy as np
import pytest

from virtlab.desktop.runtime import stick
from virtlab.robots._teleop import grip, integrate


@pytest.mark.parametrize("value", [0, 0.1, 0.13, 0.565, 1.0])
def test_stick_dead_zone_is_symmetric(value):
    expected = max(value - 0.13, 0.0) / 0.87
    assert stick(value) == expected
    assert stick(-value) == -expected


def test_keyboard_gamepad_and_button_latching():
    command = np.array([0.35, 0.23, 0.14, 0.015])
    grip(command, "C")
    assert command[3] == 0
    state = SimpleNamespace(axes=[1, -1, 1, 0.13], buttons=[0, 0])
    integrate(command, 60, {"D", "W", "S", "Q"}, state)
    assert command == pytest.approx([0.356, 0.233, 0.137, 0])
    state.buttons = [1, 1]
    integrate(command, 60, {"A", "S", "Q", "E"}, state)
    assert command == pytest.approx([0.356, 0.233, 0.137, 0.075])
    integrate(command, 60, {"Ctrl+D"}, None)
    assert command == pytest.approx([0.356, 0.233, 0.137, 0.075])


def test_simulation_time_and_cartesian_limits():
    slow = np.array([0.0, 0, 0.1, 0])
    fast = slow.copy()
    grip(slow, "V")
    grip(fast, "V")
    for command, frequency in ((slow, 50), (fast, 100)):
        for _ in range(frequency):
            integrate(command, frequency, {"W", "D", "E"}, None)
    assert slow == pytest.approx(fast)
    assert slow == pytest.approx([0.18, 0.18, 0.28, 0.075])
    integrate(slow, 0.1, {"S", "A", "Q"}, None)
    assert slow.tolist() == [-0.4, -0.7, 0.008, 0.075]
    integrate(fast, 0.1, {"W", "D", "E"}, None)
    assert fast.tolist() == [0.8, 0.7, 0.9, 0.075]


def test_invalid_inputs_do_not_partially_advance_the_command():
    start = np.array([0.35, 0.23, 0.14, 0.015])
    command = start.copy()
    state = SimpleNamespace(axes=[1.0, float("nan"), 0, 0], buttons=[1, 0])
    for frequency, pad in ((50, state), (0, None), (float("inf"), None), (-5, None)):
        with pytest.raises(ValueError):
            integrate(command, frequency, {"S"}, pad)
        np.testing.assert_equal(start, command)
    with pytest.raises(ValueError):
        grip(command, "M")
    np.testing.assert_equal(start, command)
