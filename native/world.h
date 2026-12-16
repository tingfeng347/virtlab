#pragma once

#include "world_control.h"
#include "world_score.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace virtlab::panda {

struct World;

struct Parameters {
    double timestep, frequency, gravity, stable_time, timeout;
    int release_in_bin;

    bool valid() const noexcept {
        const double period = timestep * frequency;
        return timestep > 0 && frequency > 0 && period >= 1e-5 && period <= 1 &&
               std::isfinite(gravity) && std::isfinite(stable_time) && stable_time >= 0 &&
               std::isfinite(timeout) && timeout > 0 && (release_in_bin == 0 || release_in_bin == 1);
    }
};

struct Layout {
    Geometry geometry;
    double cube[3], bin[3], table_top;
};

// Optional NumPy-compatible precision for sums and bin limits. Reading and
// storing state, projecting camera pixels and advancing physics remain double.
enum ScenePrecision : unsigned {
    FloorHeight32 = 1,  // table top + bin floor
    CubeHeight32 = 2,   // table top or bin floor surface + cube half-height
    BinHeight32 = 4,    // table top + bin half-height
    BinBounds32 = 8     // bin dimensions with wall, floor and scoring tolerances
};

struct Observation {
    double time, joints[9], ee[3], gap, pick[3], place[3], action[4];
};

struct Frame {
    Observation observation;
    double cube[3];
};

struct State {
    std::int64_t cycle;
    double action[4], pick[3], place[3];
    Evaluation evaluation;
};

struct Checkpoint {
    State state;
    double memory[7];
};

// The control interval [previous end, end_cycle) used this frequency.
struct RateSpan {
    std::int64_t end_cycle;
    double frequency;
};

// Live controls for an interactive host. Optional fields are copied during
// the call. No edit changes the physical model or advances its clock.
struct Edit {
    double frequency, stable_time, timeout;
    int release_in_bin;
    const Geometry* bounds;
    int single_bin_bounds;
    const double* pick;    // 3
    const double* place;   // 3
    const double* action;  // 4
    const Evaluation* evaluation;
    const double* memory;  // 7
};

}  // namespace virtlab::panda

// All pointers are borrowed for the duration of a call unless marked otherwise.
// Status 0 means success, negative values indicate a rejected operation.
// Use a distinct drive, model, simulation data, scratch data and workspace per
// live world. Release worlds before drives and before their borrowed resources.

// Keep engine, model, scratch mjData and 6*model->nv Jacobian doubles alive.
// Pass nullptr for solver to use built-in C++ damped least squares. An optional
// host solver can preserve legacy numerical behaviour for archived experiments.
VL_API int vl_panda_drive(const virtlab::Engine* engine, const mjModel* model, mjData* scratch,
                          double* jacobian, const virtlab::panda::LeastSquares* solver,
                          virtlab::panda::Drive** out) noexcept;
VL_API void vl_panda_drive_delete(virtlab::panda::Drive* drive) noexcept;
VL_API void vl_panda_drive_map(const virtlab::panda::Drive* drive, int* joints, int* site) noexcept;
VL_API void vl_panda_drive_memory(virtlab::panda::Drive* drive, double* values, int write) noexcept;
VL_API int vl_panda_initialize(virtlab::panda::Drive* drive, mjData* data, const double* action) noexcept;
VL_API int vl_panda_solve(virtlab::panda::Drive* drive, const double* action, int iterations) noexcept;
VL_API int vl_panda_command(virtlab::panda::Drive* drive, const mjData* data, const double* action,
                            double* out) noexcept;

// Build the pair table with ngeom*ngeom bytes. Keep this table, both output
// counters, the drive and mjData alive for the lifetime of the world.
VL_API int vl_panda_contacts(const virtlab::Engine* engine, const mjModel* model,
                             std::uint8_t* flags, std::size_t count) noexcept;
VL_API int vl_panda_world(virtlab::panda::Drive* drive, mjModel* model, mjData* data,
                          const std::uint8_t* flags, int pairs, std::uint8_t* events, double* work,
                          virtlab::panda::World** out) noexcept;
VL_API void vl_panda_world_delete(virtlab::panda::World* world) noexcept;

// Reset before first use. A failed reset preserves the previous live run.
// SI units. Gravity is the signed Z component,
// frequency in Hz, release_in_bin is 0 (legacy) or 1. Geometry is the local
// half-size of each object and full wall/floor thicknesses. Layout positions
// are world-space body centres and table_top is the support surface Z.
// noise[4] gives additive subpixel XY offsets for cube followed by bin. Use
// zeros for deterministic noise-free markers, or N(0, 0.23^2) for the demo.
VL_API int vl_panda_reset(virtlab::panda::World* world, const virtlab::panda::Parameters* config,
                          const virtlab::panda::Layout* layout, const double* noise) noexcept;
// Same reset contract. A combination of ScenePrecision flags selects the
// operations that round to float32. Zero is equivalent to vl_panda_reset.
VL_API int vl_panda_reset_mixed(virtlab::panda::World* world, const virtlab::panda::Parameters* config,
                                const virtlab::panda::Layout* layout, const double* noise,
                                unsigned precision) noexcept;
// Reject the whole edit if any field is invalid. Use before an observation,
// step or checkpoint, outside an active step. Official trials keep fixed rules.
VL_API int vl_panda_edit(virtlab::panda::World* world, const virtlab::panda::Edit* edit) noexcept;
VL_API std::int64_t vl_panda_cycle(const virtlab::panda::World* world) noexcept;
VL_API void vl_panda_observe(const virtlab::panda::World* world,
                             virtlab::panda::Observation* result) noexcept;
// Use observed pick[3] and place[3] plus optional corrections supplied as XY
// vectors (use {0,0} for no correction). action[4] = TCP XYZ and gripper gap.
VL_API void vl_panda_expert(double time, const double* pick, const double* place, const double* pick_offset,
                            const double* place_offset, double* action) noexcept;
VL_API int vl_panda_step(virtlab::panda::World* world, const double* action, int count,
                          virtlab::panda::Observation* result) noexcept;
// Record the current state, optionally advancing one action first. The packed
// vector is [qpos, qvel, ctrl]. Supply room for capacity pairs of body IDs.
// A return value larger than capacity requests a larger buffer: read again
// with a null action so the same control cycle is never executed twice.
VL_API int vl_panda_frame(virtlab::panda::World* world, const double* action, int count,
                           virtlab::panda::Frame* frame, double* values, int length,
                           int* pairs, int capacity) noexcept;
VL_API const char* vl_panda_score(const virtlab::panda::World* world,
                                  virtlab::panda::Evaluation* result) noexcept;

// Save both parts. The physics buffer has vl_state_size(engine, model) doubles.
// The caller must also retain and match the engine/model, layout and settings.
VL_API int vl_panda_snapshot(const virtlab::panda::World* world, virtlab::panda::Checkpoint* saved,
                              double* physics, int count) noexcept;
VL_API int vl_panda_restore(virtlab::panda::World* world, const virtlab::panda::Checkpoint* saved,
                             const double* physics, int count) noexcept;
// The current frequency applies after the last span. The host records a span
// only when an interactive change ends a nonempty interval.
VL_API int vl_panda_restore_rates(virtlab::panda::World* world, const virtlab::panda::Checkpoint* saved,
                                   const double* physics, int count,
                                   const virtlab::panda::RateSpan* rates, std::size_t length) noexcept;
