#include "world.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace virtlab::panda {

void update(Evaluation& task, const Sample& s) noexcept {
    task.energy += s.work;
    task.collision |= bool(s.events & Collision);
    task.touch |= bool(s.events & Both);
    const double lift = s.height - task.initial_z;
    task.peak_height = std::max(task.peak_height, lift);
    if ((s.events & Both) && lift >= 0.05) {
        task.lifted = true;
        if (s.release_in_bin) task.released = task.release_valid = false;
    }
    // Once released, a falling object cannot turn another tick with an open
    // gripper into a valid release. Only a new two-finger lift rearms it.
    const bool clear = !(s.events & (Left | Right));
    if (task.lifted && !task.released && s.gap > 0.047 && clear) {
        task.released = true;
        task.release_valid = s.inside || !s.release_in_bin;
    }
    task.inside = s.inside;
    task.position_error = s.error;
    if (task.lifted && task.release_valid && task.inside && (s.events & Floor) &&
        clear && s.speed < 0.012 && !task.collision) {
        task.stable += s.dt;
        if (task.stable + 1e-9 >= s.stable_time && !task.completed) {
            task.completion_time = s.time;
            task.completed = true;
        }
    } else {
        task.stable = task.completion_time = 0;
        task.completed = false;
    }
}

const char* reason(const Evaluation& task, double timeout) noexcept {
    if (task.collision) return "rim_collision";
    if (!task.touch) return "no_grasp";
    if (!task.lifted) return "not_lifted";
    if (!task.released) return "not_released";
    if (!task.inside) return "outside_bin";
    if (!task.release_valid) return "early_release";
    if (!task.completed) return "unstable";
    if (task.completion_time > timeout + 1e-9) return "timeout";
    return "success";
}

bool valid_task(const Evaluation& task) noexcept {
    for (int value : {task.lifted, task.released, task.release_valid, task.inside,
                      task.collision, task.touch, task.completed})
        if (value != 0 && value != 1) return false;
    return std::isfinite(task.initial_z) && std::isfinite(task.peak_height) &&
           std::isfinite(task.stable) && std::isfinite(task.position_error) &&
           std::isfinite(task.energy) && std::isfinite(task.completion_time) &&
           (!task.release_valid || task.released);
}

bool valid_geometry(const Geometry& g) noexcept {
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(g.half_cube[i]) || !(g.half_cube[i] > 0) ||
            !std::isfinite(g.half_bin[i]) || !(g.half_bin[i] > 0)) return false;
    }
    return g.wall > 0 && g.wall < std::min(g.half_bin[0], g.half_bin[1]) &&
           g.floor > 0 && g.floor / 2 < g.half_bin[2];
}

// The thresholds follow the input bin's dtype. Body poses and the projected
// cube extents always come from the double-precision MuJoCo state.
template <class Real>
static bool contains(const Geometry& g, const double* rel, const double* extent) noexcept {
    const Real wall = Real(g.wall), floor = Real(g.floor);
    constexpr Real tolerance = Real(1e-5);
    return std::abs(rel[0]) + extent[0] <= Real(g.half_bin[0]) - wall + tolerance &&
           std::abs(rel[1]) + extent[1] <= Real(g.half_bin[1]) - wall + tolerance &&
           rel[2] + extent[2] <= Real(g.half_bin[2]) + tolerance &&
           rel[2] - extent[2] >= -Real(g.half_bin[2]) + floor - Real(0.003);
}

// Transform the centre and all three oriented half axes into the bin's
// coordinates. The sum of their absolute projections bounds all eight corners.
Location locate(const mjData& data, int cube, int bin, const Geometry& g,
                bool single_bin_bounds) noexcept {
    const double* box = data.xmat + 9 * bin;
    const double* block = data.xmat + 9 * cube;
    double rel[3] = {}, extent[3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k)
            rel[i] = std::fma(box[3 * k + i], data.xpos[3 * cube + k] - data.xpos[3 * bin + k],
                              rel[i]);
        for (int j = 0; j < 3; ++j) {
            double projection = 0;
            for (int k = 0; k < 3; ++k)
                projection = std::fma(box[3 * k + i], block[3 * k + j], projection);
            extent[i] = std::fma(std::abs(projection), g.half_cube[j], extent[i]);
        }
    }
    const bool inside = single_bin_bounds ? contains<float>(g, rel, extent)
                                          : contains<double>(g, rel, extent);
    return {inside, std::sqrt(rel[0] * rel[0] + rel[1] * rel[1])};
}

}  // namespace virtlab::panda

using namespace virtlab::panda;

VL_API void vl_panda_sample(Evaluation* task, const Sample* sample) noexcept {
    if (task && sample) update(*task, *sample);
}

VL_API const char* vl_panda_reason(const Evaluation* task, double timeout) noexcept {
    return task ? reason(*task, timeout) : nullptr;
}

static int location(const virtlab::Engine* engine, const mjModel* m, const mjData* d, const Geometry* g,
                    double* error, bool single_bin_bounds) noexcept {
    if (!engine || !engine->name_to_id || !m || !d || !g || !error || !valid_geometry(*g)) return -1;
    const int cube = engine->name_to_id(m, mjOBJ_BODY, "cube");
    const int bin = engine->name_to_id(m, mjOBJ_BODY, "bin");
    if (cube < 0 || bin < 0) return -1;
    const Location result = locate(*d, cube, bin, *g, single_bin_bounds);
    *error = result.error;
    return result.inside;
}

VL_API int vl_panda_location(const virtlab::Engine* engine, const mjModel* m, const mjData* d,
                             const Geometry* g, double* error) noexcept {
    return location(engine, m, d, g, error, false);
}

VL_API int vl_panda_location_f32(const virtlab::Engine* engine, const mjModel* m, const mjData* d,
                                 const Geometry* g, double* error) noexcept {
    return location(engine, m, d, g, error, true);
}

// Build a symmetric lookup once per compiled layout. The substep loop can
// record contacts even if they have ended by the next control observation.
VL_API int vl_panda_contacts(const virtlab::Engine* engine, const mjModel* m,
                             std::uint8_t* flags, std::size_t count) noexcept {
    if (!engine || !engine->name_to_id || !m) return -1;
    const auto n = static_cast<std::size_t>(m->ngeom);
    if (n * n != count || !flags) return -1;
    const int cube = engine->name_to_id(m, mjOBJ_GEOM, "cube");
    const int floor = engine->name_to_id(m, mjOBJ_GEOM, "bin_floor");
    const int bin = engine->name_to_id(m, mjOBJ_BODY, "bin");
    const int left = engine->name_to_id(m, mjOBJ_BODY, "left_finger");
    const int right = engine->name_to_id(m, mjOBJ_BODY, "right_finger");
    const int hand = engine->name_to_id(m, mjOBJ_BODY, "hand");
    if (std::min({cube, floor, bin, left, right, hand}) < 0) return -1;
    auto mark = [&](int a, int b, Contact flag) {
        flags[a * n + b] = flags[b * n + a] = flag;
    };
    std::fill_n(flags, count, 0);
    mark(floor, cube, Floor);
    for (int i = 0; i < m->ngeom; ++i) {
        const int body = m->geom_bodyid[i];
        if (body == left || body == right) mark(i, cube, body == left ? Left : Right);
        if (body != bin || i == floor) continue;
        mark(i, cube, Collision);
        for (int j = 0; j < m->ngeom; ++j) {
            const int part = m->geom_bodyid[j];
            if (part == left || part == right || part == hand) mark(j, i, Collision);
        }
    }
    return 0;
}
