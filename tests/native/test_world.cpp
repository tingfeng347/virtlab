// Independent C++ regression checks. No interpreter, renderer or model files.
#include "world.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

using namespace virtlab::panda;

namespace {

void check_residual(const double* jt) {
    const double error[] = {0.018, 0.015, -0.001, 0.6, -0.7, 0.24};
    constexpr double damping = 2e-5;
    double delta[7];
    assert(damped_step(jt, error, damping, delta));
    // Check the regularised least-squares stationarity equation independently:
    // J^T (J delta - error) + damping delta = 0.
    double residual[6];
    for (int i = 0; i < 6; ++i) {
        residual[i] = -error[i];
        for (int k = 0; k < 7; ++k) residual[i] += jt[6 * k + i] * delta[k];
    }
    for (int i = 0; i < 7; ++i) {
        double gradient = damping * delta[i];
        for (int k = 0; k < 6; ++k) gradient += jt[6 * i + k] * residual[k];
        assert(std::abs(gradient) < 1e-9);
    }
}

void test_solver() {
    double jt[42]{};
    check_residual(jt);
    for (int i = 0; i < 42; ++i) jt[i] = std::sin(0.52 * i);
    check_residual(jt);  // rank-deficient
    for (int i = 0; i < 6; ++i) jt[i * 6 + i] += 1;
    check_residual(jt);
    double error[6]{}, delta[7];
    assert(!damped_step(jt, error, 0.0, delta));
    jt[13] = std::numeric_limits<double>::quiet_NaN();
    assert(!damped_step(jt, error, 2e-5, delta));
}

void test_abi_rejects_invalid_arguments() {
    assert(vl_panda_drive(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) < 0);
    assert(vl_panda_world(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr) < 0);
    World* rejected = nullptr;
    assert(vl_panda_world(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, &rejected) < 0);
    assert(rejected == nullptr);
    assert(vl_panda_reset(nullptr, nullptr, nullptr, nullptr) < 0);
    assert(vl_panda_cycle(nullptr) < 0);
    assert(vl_panda_score(nullptr, nullptr) == nullptr);
    assert(vl_panda_contacts(nullptr, nullptr, nullptr, 0) < 0);
    assert(vl_panda_step(nullptr, nullptr, 4, nullptr) < 0);
    assert(vl_panda_frame(nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, 0) < 0);
    assert(vl_panda_snapshot(nullptr, nullptr, nullptr, 0) < 0);
    assert(vl_panda_restore(nullptr, nullptr, nullptr, 0) < 0);
    assert(vl_state_size(nullptr, nullptr) < 0);
    assert(vl_capture(nullptr, nullptr, nullptr, nullptr, 0) < 0);
    assert(vl_restore(nullptr, nullptr, nullptr, nullptr, 0) < 0);
    assert(vl_advance(nullptr, nullptr, nullptr, nullptr, 0, 0, 50, nullptr, 0, nullptr, nullptr) < 0);

    Geometry g{{0.02, 0.02, 0.02}, {0.12, 0.09, 0.05}, 0.008, 0.008};
    assert(valid_geometry(g));
    g.floor = 0.10;
    assert(!valid_geometry(g));
    g.floor = 0.008;
    g.wall = 0.09;
    assert(!valid_geometry(g));
    g.wall = 0.008;
    g.half_cube[0] = std::numeric_limits<double>::quiet_NaN();
    assert(!valid_geometry(g));
}

void test_controller_and_evaluator() {
    const double pick[] = {0.39, 0.0, 0.02}, place[] = {0.53, -0.22, 0.028};
    const double zero[] = {0.0, 0.0}, offset[] = {0.0, 0.04};
    double action[4];
    vl_panda_expert(3.0, pick, place, zero, offset, action);
    assert(action[0] == pick[0] && action[1] == pick[1] && action[3] == 0.0);
    vl_panda_expert(7.5, pick, place, zero, offset, action);
    assert(action[0] == place[0] && action[1] == place[1] + offset[1] && action[3] == 0.075);

    Evaluation eval{};
    eval.initial_z = pick[2];
    update(eval, {0.1, 0.04, 0.1, 0.2, 0.1, 0.02, 4.0, 0.02, Both, false, true});
    assert(std::strcmp(reason(eval, 10.0), "not_released") == 0);
    update(eval, {0.028, 0.07, 0, 0.0, 0.1, 0.02, 7.5, 0.02, Floor, true, true});
    assert(std::strcmp(reason(eval, 10.0), "success") == 0);
    assert(std::strcmp(reason(eval, 7.0), "timeout") == 0);
}

}  // namespace

int main() {
    test_abi_rejects_invalid_arguments();
    test_solver();
    test_controller_and_evaluator();
}
