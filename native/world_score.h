#pragma once

#include "world_engine.h"

#include <cstdint>

namespace virtlab::panda {

// The same task memory is used by live worlds, saved branches and independent
// scorer tests. It intentionally contains no reward or policy state.
struct Evaluation {
    double initial_z, peak_height;
    int lifted, released, release_valid, inside;
    double stable;
    int collision;
    double position_error;
    int touch;
    double energy, completion_time;
    int completed;
};

struct Sample {
    double height, gap, speed, error, work, dt, time, stable_time;
    int events, inside, release_in_bin;
};

struct Geometry {
    double half_cube[3], half_bin[3], wall, floor;
};

enum Contact : unsigned char {
    Left = 1, Right = 2, Collision = 4, Floor = 8, Both = 128
};

struct Location {
    bool inside;
    double error;
};

void update(Evaluation& task, const Sample& sample) noexcept;
const char* reason(const Evaluation& task, double timeout) noexcept;
Location locate(const mjData& data, int cube, int bin, const Geometry& geometry,
                bool single_bin_bounds = false) noexcept;
bool valid_task(const Evaluation& task) noexcept;
bool valid_geometry(const Geometry& geometry) noexcept;

}  // namespace virtlab::panda

// Update a standalone evaluator. The reason string is owned by the runtime.
VL_API void vl_panda_sample(virtlab::panda::Evaluation* task, const virtlab::panda::Sample* sample) noexcept;
VL_API const char* vl_panda_reason(const virtlab::panda::Evaluation* task, double timeout) noexcept;
// Return 1 inside the bin, 0 outside, or -1 on invalid input. Error is in metres.
VL_API int vl_panda_location(const virtlab::Engine* engine, const mjModel* model, const mjData* data,
                             const virtlab::panda::Geometry* geometry, double* error) noexcept;
// Same inputs and pose arithmetic. Only the bin bounds round to float32.
VL_API int vl_panda_location_f32(const virtlab::Engine* engine, const mjModel* model, const mjData* data,
                                 const virtlab::panda::Geometry* geometry, double* error) noexcept;
