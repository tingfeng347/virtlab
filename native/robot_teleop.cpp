// The desktop supplies sampled inputs. Cartesian motion follows the simulation
// clock even when the viewport skips a frame or a gamepad is disconnected.
#include "robot_teleop.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr double kDeadZone = 0.13;
constexpr double kSpeed = 0.18;  // metres per simulated second
constexpr double kLower[] = {-0.4, -0.7, 0.008};
constexpr double kUpper[] = {0.8, 0.7, 0.9};
constexpr double kClosed = 0;
constexpr double kOpen = 0.075;
}  // namespace

VL_API double vl_robot_stick(double axis) noexcept {
    if (!std::isfinite(axis)) return axis;
    const double movement = std::max(0., std::abs(axis) - kDeadZone);
    return std::copysign(movement, axis) / (1. - kDeadZone);
}

// Keyboard grip events apply even while paused. They are latched until the
// next explicit key or controller button, independently of held motion keys.
VL_API int vl_robot_grip(double* command, int count, int key) noexcept {
    if (!command || count != 4 || (key != 'C' && key != 'V')) return -1;
    command[3] = key == 'C' ? kClosed : kOpen;
    return 0;
}

VL_API int vl_robot_teleop(double* command, int count, double frequency, const char* held, double left_x,
                           double left_y, double right_y, int close, int open) noexcept {
    if (!command || count != 4 || !held) return -1;
    if (!(frequency > 0 && std::isfinite(frequency)) || !std::isfinite(left_x) ||
        !std::isfinite(left_y) || !std::isfinite(right_y))
        return -2;
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(command[i])) return -2;
    }

    auto down = [&](char key) { return std::strchr(held, key) != nullptr; };
    const double direction[] = {down('D') - down('A') + vl_robot_stick(left_x),
                                down('W') - down('S') - vl_robot_stick(left_y),
                                down('E') - down('Q') - vl_robot_stick(right_y)};
    const double dt = 1. / frequency;
    if (!std::isfinite(dt)) return -2;
    for (int i = 0; i < 3; ++i) {
        command[i] = std::clamp(command[i] + direction[i] * dt * kSpeed, kLower[i], kUpper[i]);
    }
    if (open)
        command[3] = kOpen;
    else if (close)
        command[3] = kClosed;
    return 0;
}
