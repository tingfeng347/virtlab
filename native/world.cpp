// A per-model Panda session. The host retains the MuJoCo handles, RNG stream
// and serialisation format. This session owns the clock, control transition,
// marker readings, evaluation and checkpoint admission.
#include "world.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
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
    bool ready{};
    bool single_bin_bounds{};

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
        return std::isfinite(output[0]) && std::isfinite(output[1]) && std::isfinite(z);
    }

    int reset(const Parameters& params, const Layout& scene, const double* noise,
              unsigned precision) noexcept {
        if (!params.valid()) return -9;
        if (!finite(scene.cube) || !finite(scene.bin) || !std::isfinite(scene.table_top) ||
            !std::all_of(noise, noise + 4, [](double v) { return std::isfinite(v); })) return -2;
        if (!valid_geometry(scene.geometry)) return -13;
        if (precision & ~(FloorHeight32 | CubeHeight32 | BinHeight32 | BinBounds32)) return -1;
        if (!ready) return start(params, scene, noise, precision);

        // The scene can reuse the existing model, yet still fail after setConst
        // (e.g. a marker behind the camera or an unavailable numeric provider).
        // Save both the integration state and the mutable parts of the layout.
        const int size = vl_state_size(&drive.engine, &model);
        if (size <= 0) return -1;
        std::unique_ptr<double[]> physics(new (std::nothrow) double[size]);
        if (!physics) return -8;
        if (int status = vl_capture(&drive.engine, &model, &data, physics.get(), size)) return status;
        const Parameters previous_config = config;
        const Geometry previous_geometry = geometry;
        const State previous_state = state;
        const auto previous_events = *events;
        const double previous_work = *work;
        double previous_cube[3], previous_bin[3], previous_memory[7];
        std::copy_n(model.body_pos + 3 * cube, 3, previous_cube);
        std::copy_n(model.body_pos + 3 * bin, 3, previous_bin);
        std::copy_n(drive.memory, 7, previous_memory);

        ready = false;
        const int status = start(params, scene, noise, precision);
        if (status == 0) return 0;
        configure(previous_config, previous_geometry, previous_cube, previous_bin);
        if (int error = vl_restore(&drive.engine, &model, &data, physics.get(), size)) return error;
        std::copy_n(previous_memory, 7, drive.memory);
        state = previous_state;
        *events = previous_events;
        *work = previous_work;
        ready = true;
        return status;
    }

    void configure(const Parameters& params, const Geometry& shape, const double* cube_pos,
                   const double* bin_pos) noexcept {
        config = params;
        geometry = shape;
        model.opt.timestep = config.timestep;
        model.opt.gravity[0] = model.opt.gravity[1] = 0;
        model.opt.gravity[2] = config.gravity;
        position(cube, cube_pos);
        position(bin, bin_pos);
        drive.engine.set_const(&model, &data);
    }

    int start(const Parameters& params, const Layout& scene, const double* noise,
              unsigned precision) noexcept {
        configure(params, scene.geometry, scene.cube, scene.bin);
        const Engine& engine = drive.engine;
        engine.reset_data(&model, &data);
        engine.forward(&model, &data);
        *events = 0;
        *work = 0;
        state = {};
        // A tensor-backed scene may mix single and double precision. Round
        // each sum in its source dtype before camera projection or IK.
        const auto add = [precision](double a, double b, ScenePrecision flag) {
            return (precision & flag) ? float(a) + float(b) : a + b;
        };
        const double floor = add(scene.table_top, geometry.floor, FloorHeight32);
        const double cube_z = add(scene.table_top, geometry.half_cube[2], CubeHeight32);
        const double bin_z = add(scene.table_top, geometry.half_bin[2], BinHeight32);
        if (!marker(cube, cube_z, noise, state.pick) || !marker(bin, bin_z, noise + 2, state.place))
            return -10;
        state.place[2] = add(floor, geometry.half_cube[2], CubeHeight32);
        if (!std::isfinite(state.place[2])) return -2;
        constexpr double zero[2] = {};
        expert(0, state.pick, state.place, zero, zero, state.action);
        if (int status = drive.initialize(data, state.action)) return status;
        engine.forward(&model, &data);
        if (int status = drive.command(data, state.action, data.ctrl)) return status;
        engine.forward(&model, &data);
        state.evaluation.initial_z = data.xpos[3 * cube + 2];
        single_bin_bounds = precision & BinBounds32;
        ready = true;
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
        const auto location = locate(data, cube, bin, geometry, single_bin_bounds);
        const double* v = data.cvel + 6 * cube + 3;
        const double speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        update(state.evaluation, {data.xpos[3 * cube + 2], gap(), speed, location.error, *work,
                                  ticks * model.opt.timestep, timestamp(data.time), config.stable_time,
                                  *events, location.inside, config.release_in_bin});
        return 0;
    }

    int restore(const Checkpoint& saved, const double* physics, int count,
                const RateSpan* rates, std::size_t length) noexcept {
        // Complete all checks before mutating either the simulator or the
        // controller. Partial records must leave the live branch usable.
        const auto& s = saved.state;
        if (s.cycle < 0 || s.cycle > (1LL << 45)) return -11;
        if (!finite(s.action) || !finite(s.pick) || !finite(s.place) || !finite(saved.memory) ||
            !valid_task(s.evaluation)) return -12;
        if (!physics || count != vl_state_size(&drive.engine, &model)) return -1;
        // Sum the same absolute tick boundaries as vl_advance. Rounding a
        // segment's duration instead would move non-integral rates by a tick.
        if ((length && !rates) || length > std::size_t(s.cycle)) return -11;
        std::int64_t first = 0, ticks = 0;
        for (std::size_t i = 0; i <= length; ++i) {
            const auto [last, frequency] =
                i < length ? rates[i] : RateSpan{s.cycle, config.frequency};
            if (!(frequency > 0) || (i < length && (last <= first || last > s.cycle))) return -11;
            const double ratio = 1.0 / (config.timestep * frequency);
            if (!(ratio >= 1.0 && ratio <= 100000.0)) return -11;
            ticks += std::llround(last * ratio) - std::llround(first * ratio);
            first = last;
        }
        const double expected = ticks * config.timestep;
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
    if (!out) return -1;
    *out = nullptr;
    if (!drive || !model || !data || data == &drive->scratch || &drive->model != model ||
        !events || !work || !flags ||
        pairs != static_cast<std::int64_t>(model->ngeom) * model->ngeom) return -1;
    const auto& engine = drive->engine;
    if (!engine.step || !engine.forward || !engine.state_size || !engine.get_state ||
        !engine.set_state || !engine.reset_data || !engine.set_const || !engine.name_to_id) return -1;
    const auto name = engine.name_to_id;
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
    return vl_panda_reset_mixed(world, config, layout, noise, 0);
}

VL_API int vl_panda_reset_mixed(World* world, const Parameters* config, const Layout* layout,
                                const double* noise, unsigned precision) noexcept {
    if (!world || !config || !layout || !noise) return -1;
    return world->reset(*config, *layout, noise, precision);
}

VL_API int vl_panda_edit(World* world, const Edit* edit) noexcept {
    if (!world || !world->ready || !edit) return -1;
    auto config = world->config;
    config.frequency = edit->frequency;
    config.stable_time = edit->stable_time;
    config.timeout = edit->timeout;
    config.release_in_bin = edit->release_in_bin;
    if (!config.valid()) return -9;
    if (edit->bounds && !valid_geometry(*edit->bounds)) return -13;

    auto state = world->state;
    if (edit->pick) std::copy_n(edit->pick, 3, state.pick);
    if (edit->place) std::copy_n(edit->place, 3, state.place);
    if (edit->action) std::copy_n(edit->action, 4, state.action);
    if (edit->evaluation) state.evaluation = *edit->evaluation;
    if (!finite(state.pick) || !finite(state.place) || !finite(state.action)) return -2;
    if (!valid_task(state.evaluation)) return -12;
    if (edit->memory && !std::all_of(edit->memory, edit->memory + 7,
                                     [](double x) { return std::isfinite(x); })) return -12;

    world->config = config;
    world->state = state;
    if (edit->memory) std::copy_n(edit->memory, 7, world->drive.memory);
    if (edit->bounds) {
        world->geometry = *edit->bounds;
        world->single_bin_bounds = edit->single_bin_bounds != 0;
    }
    return 0;
}

VL_API std::int64_t vl_panda_cycle(const World* world) noexcept {
    return world && world->ready ? world->state.cycle : -1;
}

VL_API void vl_panda_observe(const World* world, Observation* result) noexcept {
    if (world && world->ready && result) world->observe(*result);
}

VL_API int vl_panda_step(World* world, const double* action, int count, Observation* result) noexcept {
    if (!world || !world->ready || !action || count != 4 || !result) return -1;
    if (int status = world->step(action)) return status;
    world->observe(*result);
    return 0;
}

VL_API int vl_panda_frame(World* world, const double* action, int count, Frame* frame,
                           double* values, int length, int* pairs, int capacity) noexcept {
    if (!world || !world->ready) return -1;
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
    if (!world || !world->ready || !result) return nullptr;
    *result = world->state.evaluation;
    return reason(*result, world->config.timeout);
}

VL_API int vl_panda_snapshot(const World* world, Checkpoint* saved, double* physics, int count) noexcept {
    if (!world || !world->ready || !saved || !physics) return -1;
    saved->state = world->state;
    std::copy_n(world->drive.memory, 7, saved->memory);
    return vl_capture(&world->drive.engine, &world->model, &world->data, physics, count);
}

VL_API int vl_panda_restore(World* world, const Checkpoint* saved, const double* physics, int count) noexcept {
    return vl_panda_restore_rates(world, saved, physics, count, nullptr, 0);
}

VL_API int vl_panda_restore_rates(World* world, const Checkpoint* saved, const double* physics,
                                   int count, const RateSpan* rates, std::size_t length) noexcept {
    if (!world || !world->ready || !saved) return -1;
    return world->restore(*saved, physics, count, rates, length);
}
