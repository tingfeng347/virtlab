// VirtLab's fixed-step execution boundary. The host owns mjModel/mjData.
// Pass functions from the already-loaded MuJoCo wheel rather than loading a
// second process-global copy of its allocator, plugins and callback registry.
#include "api.h"
#include "world_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

using virtlab::Engine;

namespace {
constexpr int kState = mjSTATE_INTEGRATION;

bool valid(const double* values, int length) {
    if (length == 0) return true;
    if (!values || length < 0) return false;
    return std::all_of(values, values + length, [](double v) { return std::isfinite(v); });
}
}  // namespace

VL_API int vl_version() { return mjVERSION_HEADER; }

VL_API int vl_state_size(const Engine* engine, const mjModel* model) {
    if (!engine || !engine->state_size || !model) return -1;
    return engine->state_size(model, kState);
}

VL_API int vl_capture(const Engine* engine, const mjModel* model, const mjData* data,
                      double* dest, int size) {
    if (!engine || !engine->get_state || !data || !dest || size < 0 ||
        size != vl_state_size(engine, model)) return -1;
    engine->get_state(model, data, dest, kState);
    return valid(dest, size) ? 0 : -2;
}

VL_API int vl_restore(const Engine* engine, const mjModel* model, mjData* data,
                      const double* source, int size) {
    if (!engine || !engine->set_state || !engine->forward || !data || !source || size < 0 ||
        size != vl_state_size(engine, model)) return -1;
    if (!valid(source, size)) return -2;
    engine->set_state(model, data, source, kState);
    engine->forward(model, data);
    // Recomputing derived values must not change the recorded warm start.
    engine->set_state(model, data, source, kState);
    return 0;
}

// Advance to the nearest physics tick of the next control boundary. Rounding
// absolute boundaries avoids long-term drift for e.g. 60 Hz control at 500 Hz.
VL_API int vl_advance(const Engine* engine, const mjModel* model, mjData* data,
                      const double* controls, int count, std::int64_t cycle, double frequency,
                      const std::uint8_t* pair_flags, int pairs, std::uint8_t* events,
                      double* work) {
    if (!engine || !engine->step || !engine->forward || !model || !data || !events || !work ||
        count < 0 || count != model->nu) return -1;
    const double dt = model->opt.timestep;
    if (!(frequency > 0 && dt > 0)) return -3;
    const double ratio = 1.0 / (frequency * dt);
    if (!(ratio >= 1.0 && ratio <= 100000.0) || cycle < 0 || cycle > (1LL << 45))
        return -3;
    if (pair_flags && pairs != static_cast<std::int64_t>(model->ngeom) * model->ngeom) return -1;
    if (!valid(controls, count)) return -2;
    const auto nsteps = std::llround((cycle + 1) * ratio) - std::llround(cycle * ratio);
    if (count > 0 && controls != data->ctrl) std::copy_n(controls, count, data->ctrl);
    *work = 0;
    *events = 0;
    for (std::int64_t step = 0; step < nsteps; ++step) {
        const double previous = data->time;
        engine->step(model, data);
        if (!(data->time > previous)) return -4;  // Includes MuJoCo instability reset.
        for (int i = 0; i < count; ++i)
            *work += dt * std::abs(data->actuator_force[i] * data->actuator_velocity[i]);
        // Sample contact events at physics cadence, including transient impacts
        // that may already have ended by the next observation.
        if (pair_flags) {
            std::uint8_t sample = 0;
            for (int i = 0; i < data->ncon; ++i) {
                const mjContact& c = data->contact[i];
                if (c.dist <= 0 && c.geom[0] >= 0 && c.geom[1] >= 0)
                    sample |= pair_flags[c.geom[0] * model->ngeom + c.geom[1]];
            }
            // Left and right contact flags must coincide on a single substep.
            if ((sample & 3) == 3) sample |= 128;
            *events |= sample;
        }
    }
    // mj_step's derived fields describe a pre-integration state. Export only
    // co-timed kinematics, contacts, sensor values and integration coordinates.
    engine->forward(model, data);
    if (!valid(data->qpos, model->nq) || !valid(data->qvel, model->nv) || !std::isfinite(*work))
        return -4;
    return static_cast<int>(nsteps);
}
