#pragma once

#include "api.h"

#include <mujoco/mujoco.h>

#include <cstdint>

namespace virtlab {

// The embedding process owns the MuJoCo module and its model/data handles.
// Resolve once from that module so every world uses the same allocator,
// plugin registry and callbacks, including Python plugins.
struct Engine {
    decltype(&mj_step) step;
    decltype(&mj_forward) forward;
    decltype(&mj_stateSize) state_size;
    decltype(&mj_getState) get_state;
    decltype(&mj_setState) set_state;
    decltype(&mj_resetData) reset_data;
    decltype(&mj_resetDataKeyframe) reset_data_keyframe;
    decltype(&mj_name2id) name_to_id;
    decltype(&mj_setConst) set_const;
    decltype(&mj_kinematics) kinematics;
    decltype(&mj_comPos) com_pos;
    decltype(&mj_jac) jac;
};

static_assert(sizeof(mjtNum) == sizeof(double), "VirtLab requires a double-precision MuJoCo build");

}  // namespace virtlab

// Shared integration and warm-start restoration used by every model type.
VL_API int vl_version();
VL_API int vl_state_size(const virtlab::Engine* engine, const mjModel* model);
VL_API int vl_capture(const virtlab::Engine* engine, const mjModel* model, const mjData* data,
                      double* dest, int size);
VL_API int vl_restore(const virtlab::Engine* engine, const mjModel* model, mjData* data,
                      const double* source, int size);
VL_API int vl_advance(const virtlab::Engine* engine, const mjModel* model, mjData* data,
                      const double* controls, int count, std::int64_t cycle, double frequency,
                      const std::uint8_t* pair_flags, int pairs, std::uint8_t* events, double* work);
