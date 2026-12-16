#pragma once

#include "world_engine.h"

namespace virtlab::panda {

// Caller-supplied numerical workspace. delta = J^T (J J^T + lambda I)^-1 e.
// The implementation can use its existing LAPACK provider without sharing any
// world data, selecting targets or advancing the controller.
struct LeastSquares {
    double* transpose;  // 7x6, contiguous
    double* error;      // 6
    double* delta;      // 7
    int (*solve)(double lambda);
};

// Standalone 7-DOF numerical provider. The transpose is row-major, 7x6.
bool damped_step(const double* transpose, const double* error, double damping, double* delta) noexcept;

struct Drive {
    const Engine& engine;
    const mjModel& model;
    mjData& scratch;
    double* jacobian;
    LeastSquares solver;

    int site{}, hand{};
    int q[9]{}, v[7]{}, joint[7]{}, actuator[7]{}, gripper{};
    double gap_scale{}, memory[7]{};

    int bind() noexcept;
    int initialize(mjData& data, const double* action) noexcept;
    int solve(const double* action, int iterations) noexcept;
    int command(const mjData& data, const double* action, double* controls) noexcept;
};

void expert(double t, const double* pick, const double* place, const double* pick_offset,
            const double* place_offset, double* action) noexcept;

}  // namespace virtlab::panda
