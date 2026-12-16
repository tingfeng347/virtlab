// A per-model Panda session. The host retains the MuJoCo handles, RNG stream
// and serialisation format. This session owns the clock, control transition,
// marker readings, evaluation and checkpoint admission.
#include "world.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>

namespace virtlab::panda {

namespace {

template <std::size_t N>
bool finite(const double (&values)[N]) noexcept {
    return std::all_of(values, values + N, [](double v) { return std::isfinite(v); });
}

// Python recordings round the simulated time to 12 decimal digits. Multiplying
// by 1e12 can turn a non-tie into a tie. Recover the low product in this case
// so a resumed trial hits exactly the same controller knots as the original.
double timestamp(double time) noexcept {
    if (std::abs(time) >= 8192) return time;  // An ulp already exceeds 1e-12.
    const double scaled = time * 1e12;
    double rounded = std::nearbyint(scaled);
    if (std::abs(scaled - rounded) == 0.5) {
        const double tail = std::fma(time, 1e12, -scaled);
        if (tail > 0) rounded = std::ceil(scaled);
        if (tail < 0) rounded = std::floor(scaled);
    }
    return rounded / 1e12;
}

}  // namespace

struct World {
    Drive& drive;
    mjModel& model;
    mjData& data;
    const std::uint8_t* flags;
    int pairs;
    std::uint8_t* events;
    double* work;
    int cube, bin, overhead;
    Parameters config{};
    Geometry geometry{};
    State state{};

    void position(int body, const double* xyz) noexcept {
        std::copy_n(xyz, 3, model.body_pos + 3 * body);
        if (model.body_jntnum[body]) {
            const int joint = model.body_jntadr[body];
            std::copy_n(xyz, 3, model.qpos0 + model.jnt_qposadr[joint]);
        }
    }

    // A single synthetic overhead measurement per reset. Subpixel noise is
    // provided by the recorded RNG stream. No live object poses reach a policy.
    bool marker(int body, double z, const double* noise, double* output) const noexcept {
        const double* camera = data.cam_xpos + 3 * overhead;
        const double* axes = data.cam_xmat + 9 * overhead;
        double local[3] = {};
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k)
                local[i] = std::fma(axes[3 * k + i], data.xpos[3 * body + k] - camera[k], local[i]);
        if (!finite(local) || local[2] >= -1e-6) return false;
        constexpr double focal = 922.0714209461597;  // 480 / tan(55 degrees / 2).
        for (int i = 0; i < 2; ++i) {
            const double pixel = std::nearbyint(focal * local[i] / -local[2]) + noise[i];
            output[i] = camera[i] + pixel * (camera[2] - z) / focal;
        }
        output[2] = z;
        return true;
    }

    int reset(const Parameters& params, const Layout& scene, const double* noise) noexcept {
        if (!params.valid()) return -9;
        if (!finite(scene.cube) || !finite(scene.bin) || !finite(scene.geometry.half_cube) ||
            !finite(scene.geometry.half_bin) || !std::isfinite(scene.table_top)) return -2;
        config = params;
        geometry = scene.geometry;
        model.opt.timestep = config.timestep;
        model.opt.gravity[0] = model.opt.gravity[1] = 0;
        model.opt.gravity[2] = config.gravity;
        position(cube, scene.cube);
        position(bin, scene.bin);
        const Engine& engine = drive.engine;
        engine.set_const(&model, &data);
        engine.reset_data(&model, &data);
        engine.forward(&model, &data);
        *events = 0;
        *work = 0;
        state = {};
        if (!marker(cube, scene.table_top + geometry.half_cube[2], noise, state.pick) ||
            !marker(bin, scene.table_top + geometry.half_bin[2], noise + 2, state.place)) return -10;
        state.place[2] = scene.table_top + geometry.floor + geometry.half_cube[2];
        constexpr double zero[2] = {};
        expert(0, state.pick, state.place, zero, zero, state.action);
        if (int status = drive.initialize(data, state.action)) return status;
        engine.forward(&model, &data);
        if (int status = drive.command(data, state.action, data.ctrl)) return status;
        engine.forward(&model, &data);
        state.evaluation.initial_z = data.xpos[3 * cube + 2];
        return 0;
    }

    double gap() const noexcept { return data.qpos[drive.q[7]] + data.qpos[drive.q[8]]; }

    void observe(Observation& out) const noexcept {
        out.time = timestamp(data.time);
        for (int i = 0; i < 9; ++i) out.joints[i] = data.qpos[drive.q[i]];
        std::copy_n(data.site_xpos + 3 * drive.site, 3, out.ee);
        out.gap = gap();
        std::copy_n(state.pick, 3, out.pick);
        std::copy_n(state.place, 3, out.place);
        std::copy_n(state.action, 4, out.action);
    }

    int step(const double* input) noexcept {
        double action[4], ctrl[8];
        std::copy_n(input, 4, action);
        if (!finite(action)) return -2;
        action[3] = std::clamp(action[3], 0.0, 0.08);
        if (int status = drive.command(data, action, ctrl)) return status;
        const int ticks = vl_advance(&drive.engine, &model, &data, ctrl, 8, state.cycle,
                                     config.frequency, flags, pairs, events, work);
        if (ticks < 0) return ticks;
        ++state.cycle;
        std::copy_n(action, 4, state.action);
        const auto location = locate(data, cube, bin, geometry);
        const double* v = data.cvel + 6 * cube + 3;
        const double speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        update(state.evaluation, {data.xpos[3 * cube + 2], gap(), speed, location.error, *work,
                                  ticks * model.opt.timestep, timestamp(data.time), config.stable_time,
                                  *events, location.inside, config.release_in_bin});
        return 0;
    }

    int restore(const Checkpoint& saved, const double* physics, int count) noexcept {
        // Complete all checks before mutating either the simulator or the
        // controller. Partial records must leave the live branch usable.
        const auto& s = saved.state;
        if (s.cycle < 0 || s.cycle > (1LL << 45)) return -11;
        if (!finite(s.action) || !finite(s.pick) || !finite(s.place) || !finite(saved.memory) ||
            !valid_task(s.evaluation)) return -12;
        if (!physics || count != vl_state_size(&drive.engine, &model)) return -1;
        const double ratio = 1.0 / (config.timestep * config.frequency);
        const double expected = std::llround(s.cycle * ratio) * config.timestep;
        const double tolerance = 1e-9 * std::max({1.0, std::abs(physics[0]), std::abs(expected)});
        if (std::abs(physics[0] - expected) > tolerance) return -11;
        if (int status = vl_restore(&drive.engine, &model, &data, physics, count)) return status;
        state = s;
        std::copy_n(saved.memory, 7, drive.memory);
        *events = 0;
        *work = 0;
        return 0;
    }
};

}  // namespace virtlab::panda

using namespace virtlab::panda;

VL_API int vl_panda_world(Drive* drive, mjModel* model, mjData* data, const std::uint8_t* flags,
                          int pairs, std::uint8_t* events, double* work, World** out) noexcept {
    if (&drive->model != model || !events || !work || !flags ||
        pairs != static_cast<std::int64_t>(model->ngeom) * model->ngeom) return -1;
    const auto name = drive->engine.name_to_id;
    const int cube = name(model, mjOBJ_BODY, "cube");
    const int bin = name(model, mjOBJ_BODY, "bin");
    const int overhead = name(model, mjOBJ_CAMERA, "overhead");
    if (std::min({cube, bin, overhead}) < 0) return -5;
    for (int id : {cube, bin}) {
        if (model->body_jntnum[id] && model->jnt_type[model->body_jntadr[id]] != mjJNT_FREE) return -5;
    }
    *out = new (std::nothrow) World{*drive, *model, *data, flags, pairs, events, work, cube, bin, overhead};
    return *out ? 0 : -8;
}

VL_API void vl_panda_world_delete(World* world) noexcept { delete world; }

VL_API int vl_panda_reset(World* world, const Parameters* config, const Layout* layout,
                          const double* noise) noexcept {
    return world->reset(*config, *layout, noise);
}

VL_API std::int64_t vl_panda_cycle(const World* world) noexcept { return world->state.cycle; }

VL_API void vl_panda_observe(const World* world, Observation* result) noexcept { world->observe(*result); }

VL_API int vl_panda_step(World* world, const double* action, int count, Observation* result) noexcept {
    if (count != 4) return -1;
    if (int status = world->step(action)) return status;
    world->observe(*result);
    return 0;
}

VL_API int vl_panda_frame(World* world, const double* action, int count, Frame* frame,
                           double* values, int length, int* pairs, int capacity) noexcept {
    const auto& m = world->model;
    const auto& d = world->data;
    if (!frame || !values || length != m.nq + m.nv + m.nu || capacity < 0 ||
        (capacity && !pairs) || count != (action ? 4 : 0)) return -1;
    if (action) {
        if (int status = world->step(action)) return status;
    }
    world->observe(frame->observation);
    std::copy_n(d.xpos + 3 * world->cube, 3, frame->cube);
    std::copy_n(d.qpos, m.nq, values);
    std::copy_n(d.qvel, m.nv, values + m.nq);
    std::copy_n(d.ctrl, m.nu, values + m.nq + m.nv);
    int contacts = 0;
    for (int i = 0; i < d.ncon; ++i) {
        const auto& contact = d.contact[i];
        if (contact.dist > 0 || contact.geom[0] < 0 || contact.geom[1] < 0) continue;
        if (contacts == capacity) return d.ncon;
        pairs[2 * contacts] = m.geom_bodyid[contact.geom[0]];
        pairs[2 * contacts + 1] = m.geom_bodyid[contact.geom[1]];
        ++contacts;
    }
    return contacts;
}

VL_API const char* vl_panda_score(const World* world, Evaluation* result) noexcept {
    *result = world->state.evaluation;
    return reason(*result, world->config.timeout);
}

VL_API int vl_panda_snapshot(const World* world, Checkpoint* saved, double* physics, int count) noexcept {
    saved->state = world->state;
    std::copy_n(world->drive.memory, 7, saved->memory);
    return vl_capture(&world->drive.engine, &world->model, &world->data, physics, count);
}

VL_API int vl_panda_restore(World* world, const Checkpoint* saved, const double* physics, int count) noexcept {
    return world->restore(*saved, physics, count);
}
