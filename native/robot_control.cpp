#include "robot_control.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace virtlab::robot {
namespace {
constexpr const char* kGo2[] = {
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
};
constexpr double kCrouch[] = {0, 1.25, -2.50};
constexpr double kStand[] = {0, 0.73, -1.49};
constexpr const char* kArm[] = {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};
constexpr double kHome[] = {0, 0, 0, -1.57079, 0, 1.57079, -0.7853};
constexpr const char* kFingers[] = {"finger_joint1", "finger_joint2"};

// Preserve the importer's relative/absolute tolerances on compiler-rounded XML.
bool close(double actual, double reference) {
    return std::abs(actual - reference) <= 1e-8 + 1e-5 * std::abs(reference);
}

bool gear_is_direct(const mjModel& m, int motor) {
    constexpr double unit[] = {1, 0, 0, 0, 0, 0};
    return std::equal(std::begin(unit), std::end(unit), m.actuator_gear + 6 * motor, close);
}

std::string range(double lower, double upper) {
    std::ostringstream text;
    text << '[' << lower << ", " << upper << ']';
    return text.str();
}
}  // namespace

Kind identify(const Engine& engine, const mjModel& m) {
    auto found = [&](const char* name) { return engine.name_to_id(&m, mjOBJ_JOINT, name) >= 0; };
    if (std::count_if(std::begin(kGo2), std::end(kGo2), found) >= 6) return Kind::Go2;
    if (std::all_of(std::begin(kArm), std::end(kArm), found) &&
        std::any_of(std::begin(kFingers), std::end(kFingers), found))
        return Kind::Panda;
    return Kind::Generic;
}

void validate(const Controls& spec, const Targets& targets) {
    const int count = spec.count;
    if (count < 0 || count > kMaxChannels || targets.mask >> count)
        throw std::invalid_argument("No verified position controller for this model");
    for (int i = 0; i < count; ++i) {
        if (!(targets.mask & (1u << i))) continue;
        const auto& binding = spec.channel[i];
        const double x = targets.value[i];
        if (!(std::isfinite(x) && x >= binding.lower && x <= binding.upper)) {
            throw std::invalid_argument(std::string(binding.name) + ": target outside " +
                                        range(binding.lower, binding.upper));
        }
    }
}

Controller::Controller(const Engine& engine, const mjModel& m, Kind kind)
    : engine_(engine), model_(m), kind_(kind) {
    if (kind == Kind::Go2)
        bind_go2();
    else if (kind == Kind::Panda)
        bind_panda();
    else
        throw std::invalid_argument("No compatible robot controller");
}

int Controller::joint(const char* name, mjtJoint kind, std::array<double, 3> axis, double first,
                      double last) const {
    const auto& m = model_;
    const int id = engine_.name_to_id(&m, mjOBJ_JOINT, name);
    if (id < 0) throw std::invalid_argument(std::string(name) + ": missing joint");
    if (m.jnt_type[id] != kind || !std::equal(axis.begin(), axis.end(), m.jnt_axis + 3 * id, close))
        throw std::invalid_argument(std::string(name) + ": incompatible type or axis");
    const double* bounds = m.jnt_range + 2 * id;
    if (!m.jnt_limited[id] ||
        !(bounds[0] <= std::min(first, last) && std::max(first, last) <= bounds[1]))
        throw std::invalid_argument(std::string(name) + ": motion outside joint limits " +
                                    range(bounds[0], bounds[1]));
    return id;
}

int Controller::motor(int joint, const char* name, const char* expected) const {
    const auto& m = model_;
    int index = -1;
    int count = 0;
    for (int i = 0; i < m.nu; ++i) {
        if (m.actuator_trntype[i] == mjTRN_JOINT && m.actuator_trnid[2 * i] == joint) {
            index = i;
            ++count;
        }
    }
    if (count != 1)
        throw std::invalid_argument(std::string(name) + ": expected one joint actuator, found " +
                                    std::to_string(count));
    const auto address = m.name_actuatoradr[index];
    const std::string label = address < 0 ? "" : m.names + address;
    if (!label.empty() && label != expected)
        throw std::invalid_argument(std::string(name) + ": actuator '" + label +
                                    "' conflicts with expected '" + expected + "'");
    if (!gear_is_direct(m, index))
        throw std::invalid_argument(std::string(name) + ": incompatible transmission ratio");
    if (!m.actuator_ctrllimited[index] || m.actuator_dyntype[index] != mjDYN_NONE)
        throw std::invalid_argument(std::string(name) +
                                    ": unsupported command limits or actuator dynamics");
    return index;
}

void Controller::bind_go2() {
    const auto& m = model_;
    if (m.njnt != 13 || m.jnt_type[0] != mjJNT_FREE)
        throw std::invalid_argument("Go2 requires one floating base and 12 hinge joints");
    if (m.nu != 12) throw std::invalid_argument("Go2 requires 12 motors, found " + std::to_string(m.nu));

    controls_.name = "go2.stand-pd.v1";
    controls_.count = 12;
    int parent = -1;
    for (int i = 0; i < controls_.count; ++i) {
        const int part = i % 3;
        const char* name = kGo2[i];
        const char* leg = kLegs[i / 3];
        const auto axis = part == 0 ? std::array{1., 0., 0.} : std::array{0., 1., 0.};
        const int id = joint(name, mjJNT_HINGE, axis, kCrouch[part], kStand[part]);
        const int body = m.jnt_bodyid[id];
        if (part == 0) {
            const auto* pos = m.body_pos + 3 * body;
            if ((pos[0] > 0) != (leg[0] == 'F') || (pos[1] > 0) != (leg[1] == 'L'))
                throw std::invalid_argument(std::string(name) +
                                            ": base location and leg label disagree");
        } else if (m.body_parentid[body] != parent) {
            throw std::invalid_argument(std::string(name) + ": joint is on a different leg");
        }
        parent = body;
        if (part == 2) {
            const int foot = engine_.name_to_id(&m, mjOBJ_GEOM, leg);
            if (foot < 0 || m.geom_bodyid[foot] != body)
                throw std::invalid_argument(std::string(name) + ": missing or mismatched foot contact " +
                                            leg);
            feet_[i / 3] = foot;
        }
        const std::string label(name);
        const int a = motor(id, name, label.substr(0, label.size() - 6).c_str());
        if (m.actuator_biastype[a] != mjBIAS_NONE || m.actuator_gaintype[a] != mjGAIN_FIXED ||
            m.actuator_gainprm[mjNGAIN * a] != 1)
            throw std::invalid_argument(std::string(name) + ": expected direct torque input in N m");
        controls_.channel[i] = {name, a, m.jnt_range[2 * id], m.jnt_range[2 * id + 1]};
        qpos_[i] = m.jnt_qposadr[id];
        dof_[i] = m.jnt_dofadr[id];
    }
}

void Controller::bind_panda() {
    const auto& m = model_;
    if (m.nu != 8 || m.njnt != 9)
        throw std::invalid_argument("Panda requires 7 arm and 1 gripper actuator, found " +
                                    std::to_string(m.nu) + " actuators");
    controls_.name = "panda.position.v1";
    controls_.count = 8;
    for (int i = 0; i < 7; ++i) {
        const char* name = kArm[i];
        const int id = joint(name, mjJNT_HINGE, {0, 0, 1}, kHome[i], kHome[i]);
        const int a = motor(id, name, ("actuator" + std::to_string(i + 1)).c_str());
        const double gain = m.actuator_gainprm[mjNGAIN * a];
        if (m.actuator_biastype[a] != mjBIAS_AFFINE || !(gain > 0) ||
            !close(gain, -m.actuator_biasprm[mjNBIAS * a + 1]))
            throw std::invalid_argument(std::string(name) + ": expected position input in radians");
        const double lower = std::max(m.jnt_range[2 * id], m.actuator_ctrlrange[2 * a]);
        const double upper = std::min(m.jnt_range[2 * id + 1], m.actuator_ctrlrange[2 * a + 1]);
        if (!(lower <= kHome[i] && kHome[i] <= upper))
            throw std::invalid_argument(std::string(name) + ": invalid actuator range");
        controls_.channel[i] = {name, a, lower, upper};
        qpos_[i] = m.jnt_qposadr[id];
    }
    hand_ = engine_.name_to_id(&m, mjOBJ_BODY, "hand");
    if (hand_ < 0) throw std::invalid_argument("Missing Panda hand");
    bind_gripper();
}

void Controller::bind_gripper() {
    const auto& m = model_;
    const int left = joint(kFingers[0], mjJNT_SLIDE, {0, 1, 0}, 0, 0.04);
    const int right = joint(kFingers[1], mjJNT_SLIDE, {0, 1, 0}, 0, 0.04);
    qpos_[7] = m.jnt_qposadr[left];
    qpos_[8] = m.jnt_qposadr[right];
    auto both = [&](int a, int b) { return (a == left && b == right) || (a == right && b == left); };
    constexpr double sync[] = {0, 1, 0, 0, 0};
    bool synchronized = false;
    for (int i = 0; i < m.neq; ++i) {
        if (m.eq_type[i] == mjEQ_JOINT && m.eq_active0[i] && both(m.eq_obj1id[i], m.eq_obj2id[i]) &&
            std::equal(std::begin(sync), std::end(sync), m.eq_data + mjNEQDATA * i, close))
            synchronized = true;
    }
    if (!synchronized)
        throw std::invalid_argument("finger_joint1 and finger_joint2 must be synchronized");

    int motor_count = 0;
    int a = -1;
    for (int i = 0; i < m.nu; ++i) {
        if (m.actuator_trntype[i] == mjTRN_TENDON) {
            a = i;
            ++motor_count;
        }
    }
    const double maximum = motor_count == 1 ? 255.0 : 0.04;
    if (motor_count == 1) {
        const int tendon = m.actuator_trnid[2 * a];
        const int k = m.tendon_adr[tendon];
        if (m.tendon_num[tendon] != 2 || !both(m.wrap_objid[k], m.wrap_objid[k + 1]) ||
            m.wrap_type[k] != mjWRAP_JOINT || m.wrap_type[k + 1] != mjWRAP_JOINT ||
            !close(m.wrap_prm[k], 0.5) || !close(m.wrap_prm[k + 1], 0.5))
            throw std::invalid_argument("Panda tendon must drive both fingers equally");
    } else {
        a = motor(left, kFingers[0], "actuator8");
    }

    // Maximum input must produce a 40 mm steady-state finger position. Both
    // models expose 80 mm of total opening even though the command units differ.
    const double gain = m.actuator_gainprm[mjNGAIN * a];
    const auto* bias = m.actuator_biasprm + mjNBIAS * a;
    if (!m.actuator_ctrllimited[a] || !close(m.actuator_ctrlrange[2 * a], 0) ||
        !close(m.actuator_ctrlrange[2 * a + 1], maximum) || !gear_is_direct(m, a) ||
        m.actuator_dyntype[a] != mjDYN_NONE || m.actuator_biastype[a] != mjBIAS_AFFINE || !(gain > 0) ||
        bias[0] != 0 || !close(gain * maximum, -bias[1] * 0.04))
        throw std::invalid_argument(
            std::string("Panda finger_joint1: incompatible input units, expected 0..") +
            (motor_count == 1 ? "255" : "0.04"));
    controls_.channel[7] = {"gripper", a, 0, 0.08};
    controls_.input_per_metre = maximum / 0.08;
}

void Controller::initialize(mjData& d) const {
    if (kind_ == Kind::Go2) {
        for (int i = 0; i < 12; ++i) d.qpos[qpos_[i]] = kCrouch[i % 3];
        engine_.forward(&model_, &d);
        // Place the lowest foot two millimetres above contact.
        double z = d.geom_xpos[3 * feet_[0] + 2];
        for (int foot : feet_) z = std::min(z, d.geom_xpos[3 * foot + 2]);
        d.qpos[2] += 0.024 - z;
    } else {
        for (int i = 0; i < 7; ++i) d.qpos[qpos_[i]] = kHome[i];
        d.qpos[qpos_[7]] = d.qpos[qpos_[8]] = 0.04;
    }
    command(d, {}, d.ctrl);
    engine_.forward(&model_, &d);
}

void Controller::command(const mjData& d, const Targets& targets, double* controls) const noexcept {
    if (kind_ == Kind::Go2) {
        const double s = std::clamp((d.time - 0.25) / 1.2, 0., 1.);
        const double blend = s * s * (3 - 2 * s);
        for (int i = 0; i < 12; ++i) {
            const int part = i % 3;
            const double base = kCrouch[part] + (kStand[part] - kCrouch[part]) * blend;
            const double torque = 80 * (targets.get(i, base) - d.qpos[qpos_[i]]) - 4 * d.qvel[dof_[i]];
            const int a = controls_.channel[i].actuator;
            const double* range = model_.actuator_ctrlrange + 2 * a;
            controls[a] = std::clamp(torque, range[0], range[1]);
        }
    } else {
        for (int i = 0; i < 7; ++i) controls[controls_.channel[i].actuator] = targets.get(i, kHome[i]);
        controls[controls_.channel[7].actuator] = targets.get(7, 0.08) * controls_.input_per_metre;
    }
}

double Controller::opening(const mjData& data) const noexcept {
    return data.qpos[qpos_[7]] + data.qpos[qpos_[8]];
}

const double* Controller::hand_position(const mjData& data) const noexcept {
    return data.xpos + 3 * hand_;
}
}  // namespace virtlab::robot
