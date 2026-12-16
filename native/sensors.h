#pragma once
#include <mujoco/mujoco.h>

#include <cstddef>
#include <cstdint>

#include "api.h"

// A missing vector preserves the current channel. Validate all three before
// changing anything so an incompatible trajectory cannot pollute later views.
VL_API int vl_replay_frame(const mjModel* model, mjData* data, decltype(&mj_forward) forward,
                           double time, const double* qpos, std::size_t nq, const double* qvel,
                           std::size_t nv, const double* ctrl, std::size_t nu) noexcept;

// Borrow tightly packed source and destination buffers for this call. Input
// dimensions are in pixels. A label table consists of (object id, type) pairs.
VL_API int vl_sensor_depth(const float* source, float* dest, std::size_t width, std::size_t height,
                           double near_clip, double far_clip, int zero_near, int orthographic,
                           int bottom_up) noexcept;
VL_API int vl_sensor_labels(const std::uint8_t* rgb, std::int32_t* dest, std::size_t width,
                            std::size_t height, const std::int32_t* table, std::size_t entries,
                            int bottom_up) noexcept;

VL_API int vl_trace_clock(const double* times, std::size_t count) noexcept;
// Query the result length with nullptr, then fill a caller-owned buffer.
VL_API std::size_t vl_sensor_samples(std::size_t frames, std::size_t stride, std::size_t* dest,
                                     std::size_t capacity) noexcept;
