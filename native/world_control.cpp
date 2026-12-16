#include "world.h"

#include <algorithm>
#include <cmath>
#include <new>

namespace virtlab::panda {
namespace {

double smooth(double time, double start, double end) noexcept {
    const double u = std::clamp((time - start) / (end - start), 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

}  // namespace

// The reference policy sees only the two measured landmarks and the clock.
void expert(double t, const double* pick, const double* place, const double* pick_offset,
            const double* place_offset, double* action) noexcept {
    const double traverse = smooth(t, 4.1, 5.9);
    for (int i = 0; i < 2; ++i) {
        const double start = pick[i] + pick_offset[i];
        const double target = place[i] + place_offset[i];
        action[i] = start + (target - start) * traverse;
    }
    const double descend = smooth(t, 0.45, 2.15);
    const double lift = smooth(t, 3.05, 4.20);
    const double lower = smooth(t, 5.98, 6.88);
    const double retreat = smooth(t, 7.65, 9.0);
    action[2] = pick[2] + 0.155 * (1.0 - descend) + 0.19 * lift;
    action[2] += (place[2] + 0.012 - pick[2] - 0.19) * (lower - retreat);
    action[3] = 0.075 * (1.0 - smooth(t, 2.45, 2.75) + smooth(t, 7.08, 7.36));
}

bool damped_step(const double* jt, const double* error, double damping, double* delta) noexcept {
    // Cholesky factor of JJ^T + damping I. Positive damping also handles a
    // rank-deficient Jacobian at a singular arm pose. No heap or host callback.
    if (!jt || !error || !delta || !(damping > 0.0) || !std::isfinite(damping)) return false;
    double lower[6][6] = {}, y[6] = {}, x[6] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double value = 0;
            for (int k = 0; k < 7; ++k) value += jt[6 * k + i] * jt[6 * k + j];
            if (i == j) value += damping;
            for (int k = 0; k < j; ++k) value -= lower[i][k] * lower[j][k];
            if (i == j) {
                if (!(value > 0.0) || !std::isfinite(value)) return false;
                lower[i][i] = std::sqrt(value);
            } else {
                lower[i][j] = value / lower[j][j];
            }
        }
        double value = error[i];
        for (int k = 0; k < i; ++k) value -= lower[i][k] * y[k];
        y[i] = value / lower[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double value = y[i];
        for (int k = i + 1; k < 6; ++k) value -= lower[k][i] * x[k];
        x[i] = value / lower[i][i];
    }
    for (int i = 0; i < 7; ++i) {
        delta[i] = 0;
        for (int k = 0; k < 6; ++k) delta[i] += jt[6 * i + k] * x[k];
        if (!std::isfinite(delta[i])) return false;
    }
    return true;
}

int Drive::bind() noexcept {
    auto id = [&](int kind, const char* name) { return engine.name_to_id(&model, kind, name); };
    site = id(mjOBJ_SITE, "tcp");
    hand = id(mjOBJ_BODY, "hand");
    if (site < 0 || hand < 0 || model.nu != 8) return -5;
    for (int a = 0; a < model.nu; ++a)
        if (!(model.actuator_ctrlrange[2 * a] <= model.actuator_ctrlrange[2 * a + 1])) return -5;
    const char* names[] = {"joint1", "joint2", "joint3", "joint4", "joint5",
                           "joint6", "joint7", "finger_joint1", "finger_joint2"};
    bool used[8] = {};
    for (int i = 0; i < 9; ++i) {
        const int jid = id(mjOBJ_JOINT, names[i]);
        if (jid < 0) return -5;
        q[i] = model.jnt_qposadr[jid];
        if (i >= 7) continue;
        if (!(model.jnt_range[2 * jid] <= model.jnt_range[2 * jid + 1])) return -5;
        joint[i] = jid;
        v[i] = model.jnt_dofadr[jid];
        actuator[i] = -1;
        for (int a = 0; a < model.nu; ++a) {
            if (model.actuator_trntype[a] != mjTRN_JOINT || model.actuator_trnid[2 * a] != jid)
                continue;
            if (actuator[i] != -1) return -5;
            if (!(model.actuator_gainprm[mjNGAIN * a] > 0)) return -6;
            actuator[i] = a;
            used[a] = true;
        }
        if (actuator[i] == -1) return -5;
    }
    for (int a = 0; a < model.nu; ++a)
        if (!used[a]) gripper = a;
    gap_scale = model.actuator_ctrlrange[2 * gripper + 1] / 0.08;
    return 0;
}

int Drive::initialize(mjData& data, const double* action) noexcept {
    constexpr double home[] = {0.0, -0.28, 0.0, -2.61, 0.0, 2.33, -0.78539816};
    std::copy_n(home, 7, memory);
    if (int status = solve(action, 48)) return status;
    for (int i = 0; i < 7; ++i) data.qpos[q[i]] = memory[i];
    data.qpos[q[7]] = data.qpos[q[8]] = action[3] / 2;
    return 0;
}

int Drive::solve(const double* action, int iterations) noexcept {
    for (int i = 0; i < 4; ++i)
        if (!std::isfinite(action[i])) return -2;
    double local_jt[42], local_error[6], local_delta[7];
    double* jt = solver.solve ? solver.transpose : local_jt;
    double* e = solver.solve ? solver.error : local_error;
    double* correction = solver.solve ? solver.delta : local_delta;
    double target[7];
    std::copy_n(memory, 7, target);
    for (int step = 0; step < iterations; ++step) {
        for (int i = 0; i < 7; ++i) scratch.qpos[q[i]] = target[i];
        engine.kinematics(&model, &scratch);
        engine.com_pos(&model, &scratch);
        // Sites are stale after a kinematics-only pass. Reconstruct the TCP
        // from the hand frame and align its axes with [+Y, +X, -Z].
        const double* rot = scratch.xmat + 9 * hand;
        double pos[3];
        for (int i = 0; i < 3; ++i) {
            pos[i] = scratch.xpos[3 * hand + i] + 0.103 * rot[3 * i + 2];
            e[i] = action[i] - pos[i];
        }
        e[3] = (-rot[6] - rot[5]) * 0.5;
        e[4] = (rot[7] + rot[2]) * 0.5;
        e[5] = (rot[0] - rot[4]) * 0.5;
        double distance = 0;
        for (int i = 0; i < 6; ++i) distance += e[i] * e[i];
        if (distance < 1e-12) break;
        engine.jac(&model, &scratch, jacobian, jacobian + 3 * model.nv, pos, hand);
        for (int i = 0; i < 7; ++i)
            for (int j = 0; j < 6; ++j)
                jt[6 * i + j] = jacobian[j * model.nv + v[i]];
        constexpr double damping = 2e-5;
        const bool solved = solver.solve ? solver.solve(damping) == 0
                                         : damped_step(jt, e, damping, correction);
        if (!solved) return -7;
        for (int i = 0; i < 7; ++i) {
            if (!std::isfinite(correction[i])) return -7;
            const double* bounds = model.jnt_range + 2 * joint[i];
            const double delta = std::clamp(correction[i], -0.12, 0.12);
            target[i] = std::clamp(target[i] + delta, bounds[0], bounds[1]);
        }
    }
    // A failed linear solve leaves the last usable controller state intact.
    std::copy_n(target, 7, memory);
    return 0;
}

int Drive::command(const mjData& data, const double* action, double* controls) noexcept {
    if (int status = solve(action, 4)) return status;
    for (int i = 0; i < 7; ++i) {
        const int a = actuator[i];
        controls[a] = memory[i] + data.qfrc_bias[v[i]] / model.actuator_gainprm[mjNGAIN * a];
    }
    controls[gripper] = action[3] * gap_scale;
    for (int a = 0; a < model.nu; ++a) {
        const double* bounds = model.actuator_ctrlrange + 2 * a;
        controls[a] = std::clamp(controls[a], bounds[0], bounds[1]);
    }
    return 0;
}

}  // namespace virtlab::panda

using namespace virtlab::panda;

VL_API void vl_panda_expert(double t, const double* pick, const double* place, const double* pick_offset,
                             const double* place_offset, double* action) noexcept {
    if (pick && place && pick_offset && place_offset && action)
        expert(t, pick, place, pick_offset, place_offset, action);
}

VL_API int vl_panda_drive(const virtlab::Engine* engine, const mjModel* model, mjData* scratch,
                          double* jacobian, const LeastSquares* solver, Drive** out) noexcept {
    if (!out) return -1;
    *out = nullptr;
    if (!engine || !engine->name_to_id || !engine->kinematics || !engine->com_pos || !engine->jac ||
        !model || !scratch || !jacobian) return -1;
    if (solver && (!solver->solve || !solver->transpose || !solver->error || !solver->delta)) return -1;
    auto* drive = new (std::nothrow) Drive{
        *engine, *model, *scratch, jacobian, solver ? *solver : LeastSquares{}};

    if (!drive) return -8;
    if (int status = drive->bind()) {
        delete drive;
        return status;
    }
    *out = drive;
    return 0;
}

VL_API void vl_panda_drive_delete(Drive* drive) noexcept { delete drive; }

VL_API void vl_panda_drive_map(const Drive* drive, int* joints, int* site) noexcept {
    if (!drive || !joints || !site) return;
    std::copy_n(drive->q, 9, joints);
    *site = drive->site;
}

VL_API void vl_panda_drive_memory(Drive* drive, double* values, int write) noexcept {
    if (!drive || !values) return;
    if (write) std::copy_n(values, 7, drive->memory);
    else std::copy_n(drive->memory, 7, values);
}

VL_API int vl_panda_initialize(Drive* drive, mjData* data, const double* action) noexcept {
    if (!drive || !data || !action) return -1;
    return drive->initialize(*data, action);
}

VL_API int vl_panda_solve(Drive* drive, const double* action, int iterations) noexcept {
    if (!drive || !action || iterations < 0) return -1;
    return drive->solve(action, iterations);
}

VL_API int vl_panda_command(Drive* drive, const mjData* data, const double* action, double* out) noexcept {
    if (!drive || !data || !action || !out) return -1;
    return drive->command(*data, action, out);
}
