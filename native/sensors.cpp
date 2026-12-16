#include "sensors.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
bool valid(const double* samples, std::size_t count, std::size_t required) noexcept {
    if (!samples) return count == 0;
    return count == required &&
           std::all_of(samples, samples + count, [](double v) { return std::isfinite(v); });
}

bool valid_image(std::size_t width, std::size_t height) noexcept {
    // Bound the largest destination (two int32s per pixel), including indexing.
    return width && height && height <= std::numeric_limits<std::size_t>::max() / 8 / width;
}
}  // namespace

VL_API int vl_replay_frame(const mjModel* model, mjData* data, decltype(&mj_forward) forward,
                           double time, const double* qpos, std::size_t nq, const double* qvel,
                           std::size_t nv, const double* ctrl, std::size_t nu) noexcept {
    if (!model || !data || !forward || !std::isfinite(time) || !valid(qpos, nq, model->nq) ||
        !valid(qvel, nv, model->nv) || !valid(ctrl, nu, model->nu))
        return -1;
    if (qpos) std::copy_n(qpos, nq, data->qpos);
    if (qvel) std::copy_n(qvel, nv, data->qvel);
    if (ctrl) std::copy_n(ctrl, nu, data->ctrl);
    data->time = time;
    forward(model, data);
    return 0;
}

VL_API int vl_sensor_depth(const float* source, float* dest, std::size_t width, std::size_t height,
                           double near_clip, double far_clip, int zero_near, int orthographic,
                           int bottom_up) noexcept {
    if (!source || !dest || !valid_image(width, height) ||
        !(near_clip > 0 && far_clip > near_clip && std::isfinite(far_clip)))
        return -1;
    const double range = far_clip - near_clip;
    const double product = near_clip * far_clip;
    for (std::size_t y = 0; y < height; ++y) {
        const float* row = source + (bottom_up ? height - 1 - y : y) * width;
        for (std::size_t x = 0; x < width; ++x) {
            // Invert projection in double precision: distant surfaces are
            // especially sensitive to subtraction near the clipping plane.
            const double z = zero_near ? 1.0 - row[x] : row[x];
            const double distance =
                orthographic ? far_clip - z * range : product / (near_clip + z * range);
            dest[y * width + x] = static_cast<float>(distance);
        }
    }
    return 0;
}

VL_API int vl_sensor_labels(const std::uint8_t* rgb, std::int32_t* dest, std::size_t width,
                            std::size_t height, const std::int32_t* table, std::size_t entries,
                            int bottom_up) noexcept {
    if (!rgb || !dest || !table || !entries || !valid_image(width, height)) return -1;
    for (std::size_t y = 0; y < height; ++y) {
        const auto* row = rgb + (bottom_up ? height - 1 - y : y) * width * 3;
        for (std::size_t x = 0; x < width; ++x) {
            const auto* pixel = row + x * 3;
            // MuJoCo encodes segid+1, not the geometry's index. Zero is background.
            const std::size_t id = pixel[0] | (pixel[1] << 8) | (pixel[2] << 16);
            if (id >= entries) return -2;
            const auto i = 2 * (y * width + x);
            dest[i] = table[id * 2];
            dest[i + 1] = table[id * 2 + 1];
        }
    }
    return 0;
}

VL_API int vl_trace_clock(const double* times, std::size_t count) noexcept {
    if (!times || !count) return -1;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(times[i]) || (i && times[i] <= times[i - 1])) return -1;
    }
    return 0;
}

VL_API std::size_t vl_sensor_samples(std::size_t frames, std::size_t stride, std::size_t* dest,
                                     std::size_t capacity) noexcept {
    if (!frames || !stride) return 0;
    // Include the terminal frame exactly once even for early manual stops.
    const std::size_t last = frames - 1;
    const std::size_t count = 1 + last / stride + (last % stride != 0);
    if (dest && capacity >= count) {
        for (std::size_t i = 0; i < count - 1; ++i) dest[i] = stride * i;
        dest[count - 1] = last;
    }
    return count;
}
