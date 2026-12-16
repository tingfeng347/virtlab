#include "experiment.h"
#include "experiment_stand.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace {
constexpr double kEndTolerance = 1e-7;
constexpr double kSampleTolerance = 1e-8;
constexpr double kSeekTolerance = 1e-6;
constexpr unsigned kSensors = VL_TIME | VL_JOINTS | VL_EE | VL_GRIP | VL_PICK | VL_PLACE;

unsigned required_channels(int control) noexcept {
    if (control == VL_MANUAL || control == VL_REPLAY) return 0;
    return control == VL_IDLE ? VL_EE : VL_TIME | VL_PICK | VL_PLACE;
}

bool authorized(int control, unsigned mask) noexcept {
    const unsigned required = required_channels(control);
    return !required || ((mask & required) == required && !(mask & ~kSensors));
}

bool valid_action(const VlExpAction& command) noexcept {
    return std::ranges::all_of(command.xyz_gap, [](double value) { return std::isfinite(value); });
}

bool valid_offset(const VlExpOffset& d) noexcept {
    return std::isfinite(d.at) && std::isfinite(d.x) && std::isfinite(d.y);
}

double limit(double timeout, double recorded_until, bool recorded, bool manual) noexcept {
    return recorded && !manual ? recorded_until : timeout;
}

// An episode can be stepped from either the UI or a worker, never both at
// once. Reject callback re-entry without blocking the host's event loop.
struct Lease {
    std::atomic_flag& flag;
    bool acquired;
    explicit Lease(std::atomic_flag& busy) noexcept : flag(busy), acquired(!busy.test_and_set()) {}
    ~Lease() { if (acquired) flag.clear(); }
};
}  // namespace

VL_API int vl_experiment_can_fork(double time, double timeout, double recorded_until,
                                  int recorded, int manual) noexcept {
    const auto end = limit(timeout, recorded_until, recorded, manual);
    return std::isfinite(time) && time >= 0 && std::isfinite(end) && time < end - kEndTolerance;
}

VL_API int vl_experiment_checkpoint(const VlExpCheckpoint* points, std::size_t count,
                                    std::int64_t frames, const double* at,
                                    VlExpCheckpoint* out) noexcept {
    if (!out || (count && !points) || frames < 0) return VL_EXP_INVALID;
    if (at && !std::isfinite(*at)) return VL_EXP_BRANCH_INPUT;
    const auto valid = [frames](const VlExpCheckpoint& c) {
        return c.complete && c.index >= 0 && c.index < frames && std::isfinite(c.time) &&
               c.time >= 0 && std::isfinite(c.frame_time) &&
               std::abs(c.frame_time - c.time) <= kSampleTolerance;
    };
    const VlExpCheckpoint* selected = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& c = points[i];
        if (at) {
            // An explicit seek may not silently skip a broken checkpoint.
            if (c.time <= *at + kSeekTolerance && (!selected || c.index > selected->index))
                selected = &c;
        } else if (valid(c) && (!selected || c.index < selected->index)) {
            selected = &c;
        }
    }
    if (!selected) return VL_EXP_NO_CHECKPOINT;
    if (!valid(*selected)) return VL_EXP_BAD_CHECKPOINT;
    *out = *selected;
    return VL_EXP_OK;
}

struct VlExperiment {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    VlExpSpec spec{};
    VlExpFrame frame{};
    std::int64_t replay_from = 0;
    std::vector<VlExpAction> recording;
    std::vector<VlExpOffset> changes;
    // Physics may have advanced when a recorder fails (e.g. no space left).
    // Keep the exact pending action and tick for a retry without integrating twice.
    VlExpFrame pending{};
    VlExpAction prior{};
    bool publishing = false;
    bool has_action = false;

    int fork_from(const VlExpBranch& b) {
        if (!valid_offset({b.at, b.x, b.y})) return VL_EXP_BRANCH_INPUT;
        const bool shifted = b.x != 0 || b.y != 0;
        if (b.manual && shifted) return VL_EXP_MANUAL_OFFSET;
        if ((b.checkpoint_count && !b.checkpoints) || (b.history_count && !b.history)
            || (b.replay_count && !b.replay) || b.frame_count <= 0) return VL_EXP_INVALID;

        VlExpCheckpoint cp{};
        const int status = vl_experiment_checkpoint(b.checkpoints, b.checkpoint_count, b.frame_count,
                                                    &b.at, &cp);
        if (status != VL_EXP_OK) return status;
        const bool recorded = spec.control == VL_MANUAL;
        if (!vl_experiment_can_fork(cp.time, spec.timeout, b.recorded_until, recorded, b.manual))
            return VL_EXP_TERMINAL;

        frame.index = cp.index;
        frame.time = cp.time;
        frame.duration = limit(spec.timeout, b.recorded_until, recorded, b.manual);
        frame.next_checkpoint = cp.time + spec.interval;
        if (b.manual) {
            frame.control = VL_MANUAL;
            return VL_EXP_OK;
        }
        if (recorded) {
            // The recording already includes every earlier intervention.
            if (b.replay_count != static_cast<std::size_t>(b.frame_count - 1)
                || cp.index >= b.frame_count - 1) return VL_EXP_BAD_CHECKPOINT;
            frame.control = VL_REPLAY;
            // Legacy tapes can have a view-only prefix. Only commands from
            // the chosen checkpoint onward are required or retained.
            replay_from = cp.index;
            recording.assign(b.replay + replay_from, b.replay + b.replay_count);
            if (!std::ranges::all_of(recording, valid_action)) return VL_EXP_BAD_CHECKPOINT;
        } else {
            // A fork may predate its parent's change. Keep the original
            // activation times rather than applying every offset at once.
            for (std::size_t i = 0; i < b.history_count; ++i) {
                if (!valid_offset(b.history[i])) return VL_EXP_BRANCH_INPUT;
                changes.push_back(b.history[i]);
            }
        }
        if (shifted) changes.push_back({cp.time, b.x, b.y});
        return VL_EXP_OK;
    }

    int configure(const VlExpSpec& s, const VlExpBranch* branch) {
        if (s.kind < VL_DEBUG || s.kind > VL_BRANCH || (s.kind == VL_BRANCH) != (branch != nullptr)
            || !std::isfinite(s.timeout) || s.timeout <= 0) return VL_EXP_INVALID;
        if (!std::isfinite(s.interval) || s.interval < 0) return VL_EXP_INTERVAL;
        if (s.kind == VL_EVALUATION && (s.intervention || s.control == VL_MANUAL))
            return VL_EXP_INTERVENTION;
        spec = s;
        frame = {-1, 0, s.timeout, 0, 0, 0, s.control, s.observations & kSensors};
        if (branch) {
            const int error = fork_from(*branch);
            if (error) return error;
        }
        if (frame.control < VL_EXPERT || frame.control > VL_MANUAL) {
            if (!(frame.control == VL_REPLAY && !recording.empty())) return VL_EXP_CONTROLLER;
        }
        if (!authorized(frame.control, s.observations)) {
            frame.observations = required_channels(frame.control) & ~s.observations;
            return VL_EXP_OBSERVATIONS;
        }
        return VL_EXP_OK;
    }

    int update(const VlExpSettings& s) noexcept {
        if (spec.kind == VL_EVALUATION) return VL_EXP_INTERVENTION;
        if (publishing) return VL_EXP_PENDING;
        if (spec.timeout == s.timeout && spec.interval == s.interval
            && spec.observations == s.observations) return VL_EXP_OK;
        if (!std::isfinite(s.timeout) || s.timeout <= 0) return VL_EXP_TIMEOUT;
        if (!std::isfinite(s.interval) || s.interval < 0) return VL_EXP_INTERVAL;
        if (!authorized(frame.control, s.observations)) return VL_EXP_OBSERVATIONS;

        // Validate the full edit first. A replay can only last as long as
        // the recorded tape. Manual takeover uses the task deadline instead.
        spec.timeout = s.timeout;
        spec.interval = s.interval;
        spec.observations = s.observations;
        frame.observations = s.observations & kSensors;
        if (frame.control != VL_REPLAY) frame.duration = s.timeout;
        frame.done = frame.time >= frame.duration - kEndTolerance;
        return VL_EXP_OK;
    }

    int projected(const VlExpAction* base, VlExpAction& out) const noexcept {
        if (frame.control == VL_MANUAL) return VL_EXP_MISSING_INPUT;
        if (frame.control == VL_REPLAY) {
            const auto index = static_cast<std::size_t>(frame.index - replay_from);
            if (index >= recording.size()) return VL_EXP_BAD_CHECKPOINT;
            out = recording[index];
        } else {
            if (!base) return VL_EXP_CONTROLLER;
            out = *base;
        }
        if (!changes.empty()) {
            const double t = std::clamp((frame.time - 4.1) / 1.8, 0.0, 1.0);
            const double delta = t * t * (3.0 - 2.0 * t);
            for (const auto& shift : changes) {
                if (frame.time + 1e-9 < shift.at) continue;
                out.xyz_gap[0] += shift.x * delta;
                out.xyz_gap[1] += shift.y * delta;
            }
        }
        return valid_action(out) ? VL_EXP_OK : VL_EXP_COMMAND;
    }

    int command(const VlExpHost& host, void* ctx, const VlExpAction* external,
                VlExpAction& out) const noexcept {
        if (external) {
            if (spec.kind == VL_EVALUATION) return VL_EXP_INTERVENTION;
            out = *external;
            return valid_action(out) ? VL_EXP_OK : VL_EXP_COMMAND;
        }
        VlExpAction base{};
        if (frame.control != VL_MANUAL && frame.control != VL_REPLAY) {
            if (!host.policy) return VL_EXP_CONTROLLER;
            if (host.policy(ctx, frame.index, &base)) return VL_EXP_CALLBACK;
        }
        return projected(&base, out);
    }

    int publish(const VlExpHost& host, void* ctx, double time, const VlExpAction* action) noexcept {
        if (!publishing) {
            if (!std::isfinite(time) || time < 0 || (frame.index >= 0 && time <= frame.time)
                || frame.index == std::numeric_limits<std::int64_t>::max()) return VL_EXP_CLOCK;
            pending = frame;
            ++pending.index;
            pending.time = time;
            pending.done = time >= frame.duration - kEndTolerance;
            pending.checkpoint = spec.interval > 0 && time >= frame.next_checkpoint - kSampleTolerance;
            if (pending.checkpoint) pending.next_checkpoint += spec.interval;
            has_action = action != nullptr;
            if (action) prior = *action;
            publishing = true;
        } else if (time != pending.time) {
            return VL_EXP_CLOCK;
        }
        if (host.sample(ctx, &pending, has_action ? &prior : nullptr)) return VL_EXP_CALLBACK;
        publishing = false;
        frame = pending;
        return VL_EXP_OK;
    }
};

VL_API int vl_experiment_open(const VlExpSpec* spec, const VlExpBranch* branch, VlExperiment** out,
                              VlExpFrame* state) noexcept {
    if (!out) return VL_EXP_INVALID;
    *out = nullptr;
    if (!spec || !state) return VL_EXP_INVALID;
    try {
        auto episode = std::make_unique<VlExperiment>();
        const int error = episode->configure(*spec, branch);
        if (error == VL_EXP_OBSERVATIONS) state->observations = episode->frame.observations;
        if (error) return error;
        *state = episode->frame;
        *out = episode.release();
        return VL_EXP_OK;
    } catch (...) {
        return VL_EXP_MEMORY;
    }
}

VL_API void vl_experiment_close(VlExperiment* episode) noexcept { delete episode; }

VL_API int vl_experiment_sample(VlExperiment* e, const VlExpHost* host, void* ctx, double time) noexcept {
    if (!e || !host || !host->sample) return VL_EXP_INVALID;
    Lease lease(e->busy);
    if (!lease.acquired) return VL_EXP_BUSY;
    if (e->frame.index >= 0 && !e->publishing && e->spec.kind == VL_EVALUATION)
        return VL_EXP_INTERVENTION;
    return e->publish(*host, ctx, time, nullptr);
}

VL_API int vl_experiment_update(VlExperiment* e, const VlExpSettings* settings,
                                VlExpFrame* state) noexcept {
    if (!e || !settings || !state) return VL_EXP_INVALID;
    Lease lease(e->busy);
    if (!lease.acquired) return VL_EXP_BUSY;
    const int status = e->update(*settings);
    if (status == VL_EXP_OK) *state = e->frame;
    return status;
}

VL_API int vl_experiment_drive_live(VlExperiment* e, const VlExpHost* host, void* ctx,
                                    const VlExpAction* manual, int finish,
                                    const VlExpSettings* settings) noexcept {
    if (!e || !host || !host->sample || !host->advance || (finish && manual)) return VL_EXP_INVALID;
    Lease lease(e->busy);
    if (!lease.acquired) return VL_EXP_BUSY;
    if (e->publishing) return VL_EXP_PENDING;
    if (e->frame.index < 0) return VL_EXP_INVALID;
    if (settings) {
        const int status = e->update(*settings);
        if (status) return status;
    }
    while (!e->frame.done) {
        VlExpAction command{};
        const int error = e->command(*host, ctx, manual, command);
        if (error) return error;
        if (settings) {
            const int status = e->update(*settings);
            if (status) return status;
            if (e->frame.done) break;
        }
        double time = std::numeric_limits<double>::quiet_NaN();
        if (host->advance(ctx, &command, &time)) return VL_EXP_CALLBACK;
        const int status = e->publish(*host, ctx, time, &command);
        if (status) return status;
        if (!finish) break;
    }
    return VL_EXP_OK;
}

VL_API int vl_experiment_drive(VlExperiment* e, const VlExpHost* host, void* ctx,
                               const VlExpAction* manual, int finish) noexcept {
    return vl_experiment_drive_live(e, host, ctx, manual, finish, nullptr);
}

VL_API int vl_experiment_preview(VlExperiment* e, const VlExpAction* base, VlExpAction* out) noexcept {
    if (!e || !out) return VL_EXP_INVALID;
    Lease lease(e->busy);
    if (!lease.acquired) return VL_EXP_BUSY;
    if (e->publishing) return VL_EXP_PENDING;
    return e->projected(base, *out);
}

VL_API int vl_experiment_segments(VlExperiment* e, double* ends, std::size_t capacity) noexcept {
    if (!e || !ends || capacity < 4) return VL_EXP_INVALID;
    Lease lease(e->busy);
    if (!lease.acquired) return VL_EXP_BUSY;
    if (e->spec.kind != VL_DEMO || e->spec.control != VL_EXPERT) return 0;
    int count = 0;
    for (double end : {2.4, 3.8, 6.5, e->frame.time}) {
        const double start = count ? ends[count - 1] : 0.0;
        if (e->frame.time <= start) break;
        ends[count++] = std::min(end, e->frame.time);
    }
    return count;
}

VL_API int vl_experiment_robot(double seconds, int verified_go2, VlRobotFrame frame, void* ctx) noexcept {
    constexpr int rate = 50;
    constexpr double step = 1.0 / rate;
    if (!frame) return VL_EXP_INVALID;
    if (!std::isfinite(seconds) || seconds < step || seconds > 60.0) return VL_EXP_ROBOT_DURATION;
    // Match the original host's round-to-nearest-even, including half ticks.
    const double requested = seconds * rate;
    const int whole = static_cast<int>(requested);
    const double part = requested - whole;
    const int steps = whole + int(part > 0.5 || (part == 0.5 && whole % 2));
    double previous = -1;
    for (int i = 0; i <= steps; ++i) {
        double time = std::numeric_limits<double>::quiet_NaN();
        const bool checkpoint = i < steps && i % rate == 0;
        if (frame(ctx, i == 0 ? 0.0 : step, checkpoint, &time)) return VL_EXP_CALLBACK;
        if (!std::isfinite(time) || time < 0 || time <= previous) return VL_EXP_CLOCK;
        previous = time;
    }
    return verified_go2 && previous >= 2.5 - kSampleTolerance;
}

VL_API int vl_experiment_stand(const VlStandPose* poses, std::size_t count, VlStandReport* out) noexcept {
    if (!poses || !count || !out) return VL_EXP_INVALID;
    virtlab::StandCheck test(poses[0].height);
    const auto& last = poses[count - 1];
    const auto begin = last.time - 0.5 - kSampleTolerance;
    double previous = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& pose = poses[i];
        if (!std::isfinite(pose.time) || pose.time < 0 || pose.time <= previous) return VL_EXP_CLOCK;
        previous = pose.time;
        if (pose.time >= begin) test.sample(pose.height, pose.feet, pose.quaternion_w);
    }
    *out = {last.height, test.height_span(), test.support(), test.passed()};
    return VL_EXP_OK;
}

VL_API std::int64_t vl_experiment_limit(double timeout, double frequency) noexcept {
    if (!(timeout > 0 && timeout <= 3600.0)) return VL_EXP_TIMEOUT;
    const double count = std::ceil(timeout * frequency);
    if (!(count > 0 && count < double(std::int64_t{1} << 45))) return VL_EXP_LIMIT;
    // One extra control tick accommodates boundaries between physics steps.
    return static_cast<std::int64_t>(count) + 1;
}

VL_API std::int64_t vl_experiment_rollout(double time, double timeout, std::int64_t limit,
                                         VlRolloutStep advance, void* ctx) noexcept {
    if (!advance || limit <= 0) return VL_EXP_INVALID;
    if (!(timeout > 0 && timeout <= 3600.0)) return VL_EXP_TIMEOUT;
    if (!std::isfinite(time) || time < 0) return VL_EXP_LIMIT;
    std::int64_t steps = 0;
    // Legacy training samples use the sensor tolerance. Keep their trajectories
    // reproducible independently of the UI recorder's coarser end tolerance.
    while (time < timeout - kSampleTolerance) {
        if (steps >= limit) return VL_EXP_LIMIT;
        double next = std::numeric_limits<double>::quiet_NaN();
        if (advance(ctx, &next)) return VL_EXP_CALLBACK;
        if (!std::isfinite(next) || next <= time) return VL_EXP_LIMIT;
        time = next;
        ++steps;
    }
    return steps;
}
