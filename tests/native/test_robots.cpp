// The session runtime uses the embedding host's engine. This minimal, deterministic
// host exercises restart and controller semantics without a Python or MuJoCo process.
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>

#include "robot_abi.h"
#include "robot_teleop.h"

namespace {
using namespace virtlab::robot;

void exercise_session() {
    virtlab::Engine engine{};
    engine.name_to_id = [](const mjModel*, int, const char*) { return -1; };
    engine.reset_data = [](const mjModel*, mjData* d) {
        d->time = 0;
        d->qpos[0] = 0;
        d->qvel[0] = 1;
    };
    engine.step = [](const mjModel* m, mjData* d) {
        d->time += m->opt.timestep;
        d->qpos[0] += d->qvel[0] * m->opt.timestep;
    };
    engine.forward = [](const mjModel*, mjData* d) {
        d->sensordata[0] = 2 * d->qpos[0];
        d->qacc_warmstart[0] = 7;
    };
    engine.state_size = [](const mjModel*, int sig) {
        assert(sig == mjSTATE_INTEGRATION);
        return 4;
    };
    engine.get_state = [](const mjModel*, const mjData* d, double* out, int) {
        out[0] = d->time;
        out[1] = d->qpos[0];
        out[2] = d->qvel[0];
        out[3] = d->qacc_warmstart[0];
    };
    engine.set_state = [](const mjModel*, mjData* d, const double* in, int) {
        d->time = in[0];
        d->qpos[0] = in[1];
        d->qvel[0] = in[2];
        d->qacc_warmstart[0] = in[3];
    };

    mjModel m{};
    m.opt.timestep = 1. / 256;
    m.nq = m.nv = m.nsensordata = 1;
    mjData d{};
    double q = 0, v = 0, sensor = 0, warm = 0;
    d.qpos = &q;
    d.qvel = &v;
    d.sensordata = &sensor;
    d.qacc_warmstart = &warm;
    Inspection report{};
    assert(vl_robot_abi(sizeof(Inspection), sizeof(Checkpoint), sizeof(Observation), sizeof(Targets),
                        sizeof(JointEdit)));
    assert(!vl_robot_abi(0, 0, 0, 0, 0));
    Session* raw = nullptr;
    virtlab::Engine empty{};
    assert(vl_robot_create(&empty, &m, &d, true, true, &report, &raw) && !raw);
    assert(!vl_robot_create(&engine, &m, &d, true, true, &report, &raw));
    std::unique_ptr<Session, decltype(&vl_robot_destroy)> holder(raw, vl_robot_destroy);
    Targets unknown{};
    unknown.mask = 1u << 31;
    assert(vl_robot_targets(raw, &unknown, 1));
    assert(!report.failure && !report.controls.count && report.state_size == 4);
    assert(!vl_robot_step(raw, m.opt.timestep / 2, nullptr));
    assert(d.time == 0);
    assert(!vl_robot_step(raw, m.opt.timestep, nullptr));
    assert(d.time == 2 * m.opt.timestep);
    Observation frame{};
    std::array<double, 3> samples{};
    assert(!vl_robot_observe(raw, &frame, samples.data(), samples.size()));
    assert(samples[0] == frame.time && samples[1] == 1 && samples[2] == frame.time * 2);
    assert(vl_robot_observe(raw, &frame, nullptr, samples.size()));
    assert(vl_robot_observe(raw, &frame, samples.data(), samples.size() - 1));

    Checkpoint checkpoint{};
    std::array<double, 4> state{};
    warm = 19;
    assert(!vl_robot_capture(raw, &checkpoint, state.data(), state.size()));
    assert(checkpoint.cycle == 2 && checkpoint.elapsed == 1.5 * m.opt.timestep);
    assert(!vl_robot_step(raw, 1, nullptr));
    auto bad = state;
    bad[3] = std::numeric_limits<double>::quiet_NaN();
    assert(vl_robot_restore(raw, &checkpoint, bad.data(), bad.size()));
    assert(d.time == frame.time + 1);
    std::array<double, 1> replay_q{0.25}, replay_v{0.5};
    assert(!vl_robot_replay(raw, 0.125, replay_q.data(), 1, replay_v.data(), 1, nullptr, 0));
    assert(sensor == 0.5);
    assert(vl_robot_capture(raw, &checkpoint, state.data(), state.size()));
    assert(vl_robot_step(raw, 1, nullptr));
    assert(!vl_robot_restore(raw, &checkpoint, state.data(), state.size()));
    assert(q == frame.time && sensor == frame.time * 2 && warm == 19);
    assert(!vl_robot_step(raw, m.opt.timestep, nullptr));
    assert(d.time == frame.time);  // the next requested boundary is 2.5 ticks
}

void exercise_commands() {
    double command[] = {0.4, 0, 0.15, 0.075};
    assert(vl_robot_stick(0.13) == 0 && vl_robot_stick(-1) == -1);
    assert(!vl_robot_grip(command, 4, 'C'));
    assert(!vl_robot_teleop(command, 4, 50, "DW", -1, 1, -1, 0, 0));
    assert(command[0] == 0.4 && command[1] == 0 && command[2] > 0.15 && command[3] == 0);
    assert(vl_robot_teleop(command, 3, 50, "S", 0, 0, 0, 0, 1) < 0);
    assert(command[3] == 0);
}
}  // namespace

int main() {
    exercise_session();
    exercise_commands();
}
