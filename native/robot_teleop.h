#pragma once

#include "api.h"

VL_API double vl_robot_stick(double axis) noexcept;
VL_API int vl_robot_grip(double* command, int count, int key) noexcept;
VL_API int vl_robot_teleop(double* command, int count, double frequency, const char* held, double left_x,
                           double left_y, double right_y, int close, int open) noexcept;
