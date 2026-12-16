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
Location locate(const mjData& data, int cube, int bin, const Geometry& geometry) noexcept;
bool valid_task(const Evaluation& task) noexcept;
bool valid_geometry(const Geometry& geometry) noexcept;

}  // namespace virtlab::panda
