#include "robot_session.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "experiment_stand.h"

namespace virtlab::robot {
namespace {
constexpr auto kMaxCycle = std::int64_t{1} << 45;

bool finite(const double* values, mjtSize size) {
    for (mjtSize i = 0; i < size; ++i) {
        if (!std::isfinite(values[i])) return false;
    }
    return true;
}

void check_replay(std::span<const double> channel, mjtSize size, const char* name) {
    if (std::ssize(channel) != size || !finite(channel.data(), size))
        throw std::invalid_argument(std::string("Invalid replay field ") + name);
}
}  // namespace

Session::Session(const Engine& engine, mjModel& m, mjData& d, bool collisions, bool limits,
                 Inspection& report)
    : engine_(engine), model_(m), data_(d), kind_(identify(engine, m)) {
    report = {};
    report.kind = kind_ == Kind::Go2 ? "go2" : (kind_ == Kind::Panda ? "panda" : "generic");
    report.state_size = vl_state_size(&engine_, &m);
    if (!(m.opt.timestep >= 1e-5 && m.opt.timestep <= 0.1))
        throw std::invalid_argument(
            "Unsupported simulation timestep: " + std::to_string(m.opt.timestep) + " s");
    if (!collisions) {
        m.opt.disableflags |= mjDSBL_CONTACT;
        std::fill_n(m.geom_contype, m.ngeom, 0);
        std::fill_n(m.geom_conaffinity, m.ngeom, 0);
    }
    if (!limits) {
        m.opt.disableflags |= mjDSBL_LIMIT;
        std::fill_n(m.jnt_limited, m.njnt, false);
    }
    for (mjtSize i = 0; i < m.ngeom; ++i) {
        if (m.geom_type[i] == mjGEOM_PLANE) continue;
        if (m.geom_rgba[4 * i + 3] > 0) report.visible = true;
        if (m.geom_contype[i] || m.geom_conaffinity[i]) report.contact = true;
    }
    if (m.opt.disableflags & (mjDSBL_CONSTRAINT | mjDSBL_CONTACT)) report.contact = false;
    if (kind_ == Kind::Go2) {
        for (int i = 0; i < 4; ++i) feet_[i] = engine_.name_to_id(&m, mjOBJ_GEOM, kLegs[i]);
    }
    try {
        controller_.emplace(engine_, m, kind_);
    } catch (const std::invalid_argument& error) {
        warning_ = error.what();
        report.warning = warning_.c_str();
    }

    // Compatibility is a physical trial, not just a successful name match.
    // Unverified models still provide a poseable preview and passive dynamics.
    reset();
    try {
        step(m.opt.timestep * 2, nullptr);
        if (controller_ && report.contact && limits) {
            reset();
            report.trial = probe();
        }
    } catch (const std::invalid_argument& error) {
        failure_ = error.what();
        report.failure = failure_.c_str();
    }
    reset();
    if (report.trial.passed)
        report.controls = controller_->controls();
    else
        controller_.reset();
}

Trial Session::probe() {
    Trial trial{};
    trial.attempted = true;
    if (kind_ == Kind::Go2) {
        trial.start_height = data_.qpos[2];
        StandCheck hold(trial.start_height);
        step(2.0, nullptr);
        for (int i = 0; i < 10; ++i) {
            step(0.05, nullptr);
            // The historical import check measures orientation at the endpoint.
            hold.sample(data_.qpos[2], support(), i == 9 ? data_.qpos[3] : 1.);
        }
        trial.passed = hold.passed();
        trial.support = hold.support();
        trial.height_span = hold.height_span();
        trial.end_height = data_.qpos[2];
    } else {
        double before[3];
        std::copy_n(controller_->hand_position(data_), 3, before);
        Targets close{};
        close.mask = (1u << 0) | (1u << 7);
        // Only the import probe adapts to the joint and actuator limits.
        // User targets still pass through strict validation in step().
        const auto& joint = controller_->controls().channel[0];
        close.value[0] = std::clamp(0.18, joint.lower, joint.upper);
        step(0.65, &close);
        trial.closed = controller_->opening(data_);
        double sum = 0;
        for (int i = 0; i < 3; ++i) {
            const double delta = controller_->hand_position(data_)[i] - before[i];
            sum += delta * delta;
        }
        trial.hand_displacement = std::sqrt(sum);
        Targets open{};
        open.mask = 1u << 7;
        open.value[7] = 0.08;
        step(0.65, &open);
        trial.opened = controller_->opening(data_);
        trial.input_per_metre = controller_->controls().input_per_metre;
        trial.passed = std::abs(trial.closed) < 0.002 && trial.opened > 0.078 && trial.opened < 0.082 &&
                       trial.hand_displacement > 0.04;
    }
    trial.duration = data_.time;
    return trial;
}

void Session::reset() {
    cycle_ = 0;
    elapsed_ = 0;
    replay_ = false;
    targets_ = {};
    engine_.reset_data(&model_, &data_);
    if (controller_) {
        controller_->initialize(data_);
    } else {
        if (model_.nkey) engine_.reset_data_keyframe(&model_, &data_, 0);
        engine_.forward(&model_, &data_);
    }
}

void Session::initialize_controller(mjData& data) {
    if (!controller_) throw std::invalid_argument("No verified position controller for this model");
    targets_ = {};
    controller_->initialize(data);
}

void Session::validate(const Targets& targets) const {
    if (controller_)
        robot::validate(controller_->controls(), targets);
    else if (targets.mask)
        throw std::invalid_argument("No verified position controller for this model");
}

void Session::set_targets(const Targets& targets) {
    validate(targets);
    targets_ = targets;
}

void Session::command(const mjData& data, std::span<double> out) const {
    if (!controller_ || std::ssize(out) != model_.nu)
        throw std::invalid_argument("Invalid command buffer");
    controller_->command(data, targets_, out.data());
}

std::int64_t Session::boundary(double elapsed) const {
    // Match schema-1's round(elapsed / dt), including half-to-even ties.
    // Round the cumulative deadline only, retaining substep time between calls.
    const double tick = elapsed / model_.opt.timestep;
    if (!(tick >= 0 && tick <= kMaxCycle + 0.5))
        throw std::invalid_argument("Inconsistent checkpoint time");
    const auto lower = static_cast<std::int64_t>(tick);
    const double fraction = tick - static_cast<double>(lower);
    return lower + (fraction > 0.5 || (fraction == 0.5 && (lower & 1)));
}

void Session::step(double seconds, const Targets* replace) {
    if (replay_)
        throw std::invalid_argument("Replay frame only. Restore a checkpoint or reset before stepping.");
    if (!(seconds > 0 && seconds <= 60))
        throw std::invalid_argument("Expected a finite interval in (0, 60] seconds");
    const auto next = elapsed_ + seconds;
    const auto end = boundary(next);
    if (replace) set_targets(*replace);
    // Recompute feedback each physical tick, irrespective of host call frequency.
    const double frequency = std::nextafter(1. / model_.opt.timestep, 0.);
    while (cycle_ < end) {
        if (controller_) controller_->command(data_, targets_, data_.ctrl);
        std::uint8_t events;
        double work;
        const int ticks = vl_advance(&engine_, &model_, &data_, data_.ctrl, static_cast<int>(model_.nu),
                                     cycle_, frequency, nullptr, 0, &events, &work);
        if (ticks == -2) throw std::invalid_argument("Non-finite state or control input");
        if (ticks != 1) throw std::invalid_argument("MuJoCo integration became unstable");
        ++cycle_;
    }
    elapsed_ = next;
}

std::uint32_t Session::support() const noexcept {
    std::uint32_t mask = 0;
    for (int i = 0; i < data_.ncon; ++i) {
        const auto& contact = data_.contact[i];
        int a = contact.geom[0], b = contact.geom[1];
        if (a < 0 || b < 0) continue;
        if (model_.geom_bodyid[a] == 0) std::swap(a, b);
        if (model_.geom_bodyid[b] != 0) continue;
        for (int leg = 0; leg < 4; ++leg) {
            if (a == feet_[leg]) mask |= 1u << leg;
        }
    }
    return mask;
}

void Session::pose(std::span<const JointEdit> positions) {
    // Validate the whole edit before writing any joint.
    for (const auto& [id, value] : positions) {
        if (id < 0 || id >= model_.njnt ||
            (model_.jnt_type[id] != mjJNT_HINGE && model_.jnt_type[id] != mjJNT_SLIDE))
            throw std::invalid_argument("Expected a hinge or sliding joint");
        if (!std::isfinite(value) ||
            (model_.jnt_limited[id] &&
             !(value >= model_.jnt_range[2 * id] && value <= model_.jnt_range[2 * id + 1]))) {
            const int address = model_.name_jntadr[id];
            std::string name = address < 0 ? "" : model_.names + address;
            if (name.empty()) name = "joint_" + std::to_string(id);
            throw std::invalid_argument(name + ": invalid joint position");
        }
    }
    for (const auto& [id, value] : positions) data_.qpos[model_.jnt_qposadr[id]] = value;
    std::fill_n(data_.qvel, model_.nv, 0.);
    engine_.forward(&model_, &data_);
}

void Session::observe(Observation& out, std::span<double> channels) const {
    const auto& m = model_;
    if (std::ssize(channels) != m.nq + m.nv + 2 * m.nu + m.nsensordata)
        throw std::invalid_argument("Invalid robot observation buffer");
    out = {};
    out.time = data_.time;
    out.contacts = data_.ncon;
    out.targets = targets_;
    if (kind_ == Kind::Go2) {
        out.feet = support();
        if (m.njnt && m.jnt_type[0] == mjJNT_FREE) out.height = data_.qpos[2];
    } else if (kind_ == Kind::Panda && controller_) {
        out.gripper = controller_->opening(data_);
        std::copy_n(controller_->hand_position(data_), 3, out.hand);
    }
    auto* next = channels.data();
    next = std::copy_n(data_.qpos, m.nq, next);
    next = std::copy_n(data_.qvel, m.nv, next);
    next = std::copy_n(data_.ctrl, m.nu, next);
    next = std::copy_n(data_.sensordata, m.nsensordata, next);
    std::copy_n(data_.actuator_force, m.nu, next);
}

void Session::capture(Checkpoint& checkpoint, std::span<double> state) const {
    if (replay_) throw std::invalid_argument("Replay does not contain the simulator integration state");
    const int size = vl_state_size(&engine_, &model_);
    if (std::ssize(state) != size) throw std::invalid_argument("Invalid integration state");
    if (vl_capture(&engine_, &model_, &data_, state.data(), size) != 0)
        throw std::invalid_argument("Non-finite state or control input");
    checkpoint = {cycle_, elapsed_, targets_};
}

void Session::restore(const Checkpoint& checkpoint, std::span<const double> state) {
    validate(checkpoint.targets);
    if (checkpoint.cycle < 0 || checkpoint.cycle > kMaxCycle ||
        boundary(checkpoint.elapsed) != checkpoint.cycle)
        throw std::invalid_argument("Inconsistent checkpoint time");
    const int size = vl_state_size(&engine_, &model_);
    if (std::ssize(state) != size || state.empty() || !std::isfinite(state[0]))
        throw std::invalid_argument("Invalid integration state");
    const double expected = checkpoint.cycle * model_.opt.timestep;
    if (std::abs(state[0] - expected) > 1e-8 * std::max({1., std::abs(state[0]), expected}))
        throw std::invalid_argument("Physics time differs from the controller clock");

    if (vl_restore(&engine_, &model_, &data_, state.data(), size) != 0)
        throw std::invalid_argument("Invalid integration state");
    cycle_ = checkpoint.cycle;
    elapsed_ = checkpoint.elapsed;
    targets_ = checkpoint.targets;
    replay_ = false;
}

void Session::replay(double time, std::span<const double> qpos, std::span<const double> qvel,
                     std::span<const double> ctrl) {
    check_replay(qpos, model_.nq, "qpos");
    check_replay(qvel, model_.nv, "qvel");
    check_replay(ctrl, model_.nu, "ctrl");
    if (!std::isfinite(time) || time < 0) throw std::invalid_argument("Invalid replay time");
    engine_.reset_data(&model_, &data_);
    std::copy(qpos.begin(), qpos.end(), data_.qpos);
    std::copy(qvel.begin(), qvel.end(), data_.qvel);
    std::copy(ctrl.begin(), ctrl.end(), data_.ctrl);
    data_.time = time;
    engine_.forward(&model_, &data_);
    replay_ = true;
}
}  // namespace virtlab::robot
