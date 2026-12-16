// c++ -std=c++20 -Inative tests/native/test_experiments.cpp native/experiments.cpp -o build/episodes
#include "experiment.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace {
constexpr auto kAllowed = VL_TIME | VL_PICK | VL_PLACE;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

struct Trace {
    std::vector<VlExpFrame> samples;
    std::vector<VlExpAction> actions;
    double time = 0;
    int policy_calls = 0;
    bool fail_capture = false;
    bool stall = false;
    VlExperiment* reenter = nullptr;
    VlExpSettings* settings = nullptr;
};

int policy(void* user, std::int64_t index, VlExpAction* action) {
    auto& t = *static_cast<Trace*>(user);
    ++t.policy_calls;
    if (t.settings && index == 1) *t.settings = {0.1, 0.06, kAllowed};
    *action = {{0, 0, 0.1, 0.08}};
    return index < 0;
}

int advance(void* user, const VlExpAction* action, double* time) {
    auto& t = *static_cast<Trace*>(user);
    t.actions.push_back(*action);
    if (!t.stall) t.time += 0.02;
    *time = t.time;
    return 0;
}

int sample(void* user, const VlExpFrame* frame, const VlExpAction* action);
constexpr VlExpHost callbacks{policy, advance, sample};

int sample(void* user, const VlExpFrame* frame, const VlExpAction* action) {
    auto& t = *static_cast<Trace*>(user);
    if (t.reenter)
        assert(vl_experiment_drive(t.reenter, &callbacks, user, nullptr, 0) == VL_EXP_BUSY);
    if (t.fail_capture) return 1;
    if (frame->index == 0) {
        assert(!action);
    } else {
        assert(action && t.actions.back().xyz_gap[3] == action->xyz_gap[3]);
    }
    t.samples.push_back(*frame);
    return 0;
}

using Session = std::unique_ptr<VlExperiment, decltype(&vl_experiment_close)>;

Session open(const VlExpSpec& spec, const VlExpBranch* branch = nullptr, int expected = VL_EXP_OK) {
    VlExperiment* raw = nullptr;
    VlExpFrame frame{};
    assert(vl_experiment_open(&spec, branch, &raw, &frame) == expected);
    assert(bool(raw) == (expected == VL_EXP_OK));
    return Session(raw, vl_experiment_close);
}

void clock_and_recovery() {
    auto e = open({0.11, 0.05, VL_DEMO, VL_EXPERT, kAllowed, 0});
    Trace trace;
    trace.reenter = e.get();
    assert(vl_experiment_drive(e.get(), &callbacks, &trace, nullptr, 0) == VL_EXP_INVALID);
    assert(!vl_experiment_sample(e.get(), &callbacks, &trace, 0));
    assert(trace.samples.front().checkpoint);
    trace.fail_capture = true;
    assert(vl_experiment_drive(e.get(), &callbacks, &trace, nullptr, 1) == VL_EXP_CALLBACK);
    assert(vl_experiment_drive(e.get(), &callbacks, &trace, nullptr, 1) == VL_EXP_PENDING);
    assert(vl_experiment_sample(e.get(), &callbacks, &trace, 0) == VL_EXP_CLOCK);
    assert(trace.policy_calls == 1 && trace.samples.size() == 1);
    trace.fail_capture = false;
    assert(!vl_experiment_sample(e.get(), &callbacks, &trace, trace.time));
    assert(!vl_experiment_drive(e.get(), &callbacks, &trace, nullptr, 1));
    assert(trace.samples.size() == 7 && trace.actions.size() == 6 && trace.policy_calls == 6);
    for (auto& frame : trace.samples) {
        assert(bool(frame.checkpoint) == (frame.index == 0 || frame.index == 3 || frame.index == 5));
        assert(bool(frame.done) == (frame.index == 6));
    }
    double ends[4];
    assert(vl_experiment_segments(e.get(), ends, 3) == VL_EXP_INVALID);
    assert(vl_experiment_segments(e.get(), ends, 4) == 1 && ends[0] == trace.time);
    assert(!vl_experiment_drive(e.get(), &callbacks, &trace, nullptr, 1));
    assert(trace.actions.size() == 6);
}

void control_boundaries() {
    open({1, kNan, VL_DEBUG, VL_MANUAL, 0, 0}, nullptr, VL_EXP_INTERVAL);
    open({1, 0, VL_EVALUATION, VL_MANUAL, 0, 0}, nullptr, VL_EXP_INTERVENTION);
    open({1, 0, VL_EVALUATION, VL_POLICY, kAllowed, 1}, nullptr, VL_EXP_INTERVENTION);
    open({1, 0, VL_DEBUG, VL_EXPERT, VL_TIME, 0}, nullptr, VL_EXP_OBSERVATIONS);
    open({1, 0, VL_DEBUG, VL_IDLE, VL_EE | 128, 0}, nullptr, VL_EXP_OBSERVATIONS);
    open({1, 0, VL_DEBUG, VL_REPLAY, kAllowed, 0}, nullptr, VL_EXP_CONTROLLER);
    auto e = open({1, 0, VL_EVALUATION, VL_POLICY, kAllowed, 0});
    Trace t;
    assert(!vl_experiment_sample(e.get(), &callbacks, &t, 0));
    assert(!t.samples.front().checkpoint);
    VlExpAction external{{1, 2, 3, 0}};
    assert(vl_experiment_drive(e.get(), &callbacks, &t, &external, 0) == VL_EXP_INTERVENTION);
    assert(vl_experiment_sample(e.get(), &callbacks, &t, 0.02) == VL_EXP_INTERVENTION);
    assert(t.actions.empty());
    auto manual = open({1, 0, VL_DEMO, VL_MANUAL, 0, 0});
    assert(!vl_experiment_sample(manual.get(), &callbacks, &t, 0));
    assert(vl_experiment_drive(manual.get(), &callbacks, &t, nullptr, 0) == VL_EXP_MISSING_INPUT);
    external.xyz_gap[1] = kNan;
    assert(vl_experiment_drive(manual.get(), &callbacks, &t, &external, 0) == VL_EXP_COMMAND);
    assert(t.actions.empty());
    t.stall = true;
    external.xyz_gap[1] = 2;
    assert(vl_experiment_drive(manual.get(), &callbacks, &t, &external, 0) == VL_EXP_CLOCK);
}

void editable_sessions() {
    auto e = open({1.0, 0.04, VL_DEBUG, VL_EXPERT, kAllowed | VL_EE, 0});
    Trace t;
    assert(!vl_experiment_sample(e.get(), &callbacks, &t, 0));
    VlExpFrame state{};
    VlExpSettings settings{1.0, 0.04, kAllowed | VL_EE};
    t.settings = &settings;
    assert(!vl_experiment_drive_live(e.get(), &callbacks, &t, nullptr, 1, &settings));
    assert(t.samples.size() == 6 && t.samples.back().done);
    assert(t.samples[1].observations == (kAllowed | VL_EE));
    assert(t.samples[2].observations == kAllowed && t.samples[2].checkpoint);
    assert(!t.samples[4].checkpoint && t.samples[5].checkpoint);
    // Invalid edits cannot reopen a finished session or move a saved deadline.
    settings = {0.4, kNan, kAllowed};
    assert(vl_experiment_update(e.get(), &settings, &state) == VL_EXP_INTERVAL);
    settings = {0.4, 0.02, VL_TIME};
    assert(vl_experiment_update(e.get(), &settings, &state) == VL_EXP_OBSERVATIONS);
    settings = {kNan, 0.02, kAllowed};
    assert(vl_experiment_update(e.get(), &settings, &state) == VL_EXP_TIMEOUT);
    assert(!vl_experiment_drive(e.get(), &callbacks, &t, nullptr, 1));
    assert(t.samples.size() == 6);
    settings = {0.2, 0.02, kAllowed};
    assert(!vl_experiment_update(e.get(), &settings, &state));
    assert(!state.done && state.index == 5 && std::abs(state.next_checkpoint - 0.16) < 1e-9);
    assert(!vl_experiment_drive(e.get(), &callbacks, &t, nullptr, 1));
    assert(t.samples.size() == 11 && t.samples.back().done);
    auto fixed = open({1, 0.04, VL_EVALUATION, VL_EXPERT, kAllowed, 0});
    assert(!vl_experiment_sample(fixed.get(), &callbacks, &t, 0));
    assert(vl_experiment_update(fixed.get(), &settings, &state) == VL_EXP_INTERVENTION);
    assert(vl_experiment_drive_live(fixed.get(), &callbacks, &t, nullptr, 1, &settings)
           == VL_EXP_INTERVENTION);
}

void branches() {
    VlExpSpec spec{5.04, 0.1, VL_BRANCH, VL_EXPERT, kAllowed, 0};
    VlExpCheckpoint points[] = {{3, 5.04, 5.04, 1}, {0, 0, 0, 1}, {1, 5.0, 5.0, 1}};
    VlExpCheckpoint found{};
    assert(!vl_experiment_checkpoint(points, 3, 4, nullptr, &found) && found.index == 0);
    assert(vl_experiment_checkpoint(nullptr, 0, 4, nullptr, &found) == VL_EXP_NO_CHECKPOINT);
    const double cursor = 4.9999999;
    assert(!vl_experiment_checkpoint(points, 3, 4, &cursor, &found) && found.index == 1);
    points[2].frame_time += 0.01;
    assert(vl_experiment_checkpoint(points, 3, 4, &cursor, &found) == VL_EXP_BAD_CHECKPOINT);
    points[2].frame_time = 5;
    VlExpOffset previous{5.02, 1, 0};
    VlExpBranch b{};
    b.at = 4.9999999;
    b.y = 0.04;
    b.recorded_until = 5.04;
    b.frame_count = 4;
    b.checkpoints = points;
    b.checkpoint_count = 3;
    b.history = &previous;
    b.history_count = 1;
    auto child = open(spec, &b);
    previous.x = 12;  // The native driver owns a copy.
    Trace t;
    t.time = 5;
    assert(!vl_experiment_drive(child.get(), &callbacks, &t, nullptr, 1));
    assert(t.samples.size() == 2 && t.samples.front().index == 2);
    assert(!t.samples.front().checkpoint && t.actions[0].xyz_gap[0] == 0);
    assert(std::abs(t.actions[0].xyz_gap[1] - 0.02) < 1e-12);
    assert(t.actions[1].xyz_gap[0] > 0.5 && t.actions[1].xyz_gap[0] < 0.6);

    b.at = -1;
    open(spec, &b, VL_EXP_NO_CHECKPOINT);
    b.at = 5.1;
    open(spec, &b, VL_EXP_TERMINAL);
    b.at = 5;
    points[2].complete = 0;
    open(spec, &b, VL_EXP_BAD_CHECKPOINT);
    points[2].complete = 1;
    b.manual = 1;
    open(spec, &b, VL_EXP_MANUAL_OFFSET);
    b.y = 0;
    auto live = open(spec, &b);
    assert(vl_experiment_drive(live.get(), &callbacks, &t, nullptr, 0) == VL_EXP_MISSING_INPUT);

    b.manual = 0;
    spec.control = VL_MANUAL;
    spec.timeout = 10;
    open(spec, &b, VL_EXP_BAD_CHECKPOINT);
    VlExpAction tape[] = {{{0, 0, 0, 0}}, {{1, 0, 0, 0}}, {{2, 0, 0, 0}}};
    b.replay = tape;
    b.replay_count = 3;
    tape[0].xyz_gap[0] = kNan;
    b.at = 0;
    open(spec, &b, VL_EXP_BAD_CHECKPOINT);
    b.at = 5;
    auto replay = open(spec, &b);
    tape[2].xyz_gap[0] = 99;
    Trace copy;
    copy.time = 5;
    assert(!vl_experiment_drive(replay.get(), &callbacks, &copy, nullptr, 1));
    assert(copy.policy_calls == 0 && copy.actions.size() == 2);
    assert(copy.actions[0].xyz_gap[0] == 1 && copy.actions[1].xyz_gap[0] == 2);
    assert(!vl_experiment_can_fork(5.04, 10.0, 5.04, 1, 0));
    assert(vl_experiment_can_fork(5.04, 10.0, 5.04, 1, 1));
}

struct Robot {
    int samples = 0;
    int snapshots = 0;
    double t = 0;
};

int robot_frame(void* ctx, double step, int checkpoint, double* time) {
    auto& robot = *static_cast<Robot*>(ctx);
    assert(step == (robot.samples == 0 ? 0 : 0.02));
    ++robot.samples;
    robot.snapshots += checkpoint;
    robot.t += step;
    *time = robot.t;
    return 0;
}

void timed_stand() {
    Robot tiny, exact, unnamed;
    assert(vl_experiment_robot(0.01, 1, robot_frame, &tiny) == VL_EXP_ROBOT_DURATION);
    assert(vl_experiment_robot(0.05, 1, robot_frame, &tiny) == 0);
    assert(tiny.samples == 3 && tiny.snapshots == 1);
    assert(vl_experiment_robot(3, 1, robot_frame, &exact) == 1);
    assert(exact.samples == 151 && exact.snapshots == 3);
    assert(vl_experiment_robot(3, 0, robot_frame, &unnamed) == 0);

    VlStandPose poses[] = {{0, 0.10, 0.2, 0}, {2, 0.30, 0.99, 15}, {2.5, 0.305, -0.99, 15}};
    VlStandReport grade;
    assert(!vl_experiment_stand(poses, 3, &grade) && grade.success && grade.support == 15);
    poses[1].quaternion_w = 0.97;
    assert(!vl_experiment_stand(poses, 3, &grade) && !grade.success);
    poses[1].quaternion_w = 1;
    poses[1].feet = 7;
    assert(!vl_experiment_stand(poses, 3, &grade) && !grade.success && grade.support == 7);
    poses[1].feet = 15;
    poses[1].height = 0.29;
    assert(!vl_experiment_stand(poses, 3, &grade) && !grade.success && grade.height_span > 0.01);
    poses[1].time = 2.5;
    assert(vl_experiment_stand(poses, 3, &grade) == VL_EXP_CLOCK);
}

int rollout_tick(void* ctx, double* time) {
    auto& t = *static_cast<Trace*>(ctx);
    if (t.fail_capture) return 1;
    if (!t.stall) t.time += 0.02;
    *time = t.time;
    return 0;
}

void rollout_budget() {
    assert(vl_experiment_limit(1.0, 50) == 51);
    assert(vl_experiment_limit(1.01, 50) == 52);
    assert(vl_experiment_limit(0, 50) == VL_EXP_TIMEOUT);
    assert(vl_experiment_limit(3601, 50) == VL_EXP_TIMEOUT);
    Trace t;
    assert(vl_experiment_rollout(0, 0.04 + 1e-9, 3, rollout_tick, &t) == 2);
    assert(vl_experiment_rollout(t.time, 0.04 + 1e-7, 3, rollout_tick, &t) == 1);
    assert(vl_experiment_rollout(t.time, 1.0, 1, rollout_tick, &t) == VL_EXP_LIMIT);
    t.stall = true;
    assert(vl_experiment_rollout(t.time, 1.0, 50, rollout_tick, &t) == VL_EXP_LIMIT);
    t.fail_capture = true;
    assert(vl_experiment_rollout(t.time, 1.0, 50, rollout_tick, &t) == VL_EXP_CALLBACK);
}
}  // namespace

int main() {
    assert(vl_experiment_open(nullptr, nullptr, nullptr, nullptr) == VL_EXP_INVALID);
    vl_experiment_close(nullptr);
    clock_and_recovery();
    control_boundaries();
    editable_sessions();
    branches();
    timed_stand();
    rollout_budget();
}
