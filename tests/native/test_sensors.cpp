#include <array>
#include <cassert>
#include <limits>

#include "sensors.h"

int main() {
    std::array<std::size_t, 5> samples{99};
    assert(vl_sensor_samples(8, 2, nullptr, 0) == 5);
    assert(vl_sensor_samples(8, 2, samples.data(), 3) == 5 && samples[0] == 99);
    assert(vl_sensor_samples(8, 2, samples.data(), samples.size()) == 5);
    assert((samples == std::array<std::size_t, 5>{0, 2, 4, 6, 7}));
    assert(vl_sensor_samples(1, 2, samples.data(), 1) == 1 && samples[0] == 0);
    assert(vl_sensor_samples(5, 2, samples.data(), 3) == 3 && samples[2] == 4);
    assert(vl_sensor_samples(1, 0, nullptr, 0) == 0);
    const double times[] = {0, 0.1, 0.1, std::numeric_limits<double>::quiet_NaN()};
    assert(vl_trace_clock(times, 2) == 0 && vl_trace_clock(times, 3) != 0);
    assert(vl_trace_clock(times + 3, 1) != 0);
    const float raw[] = {1, 0, 0.5, 1};
    float distance[4]{};
    assert(vl_sensor_depth(raw, distance, 2, 2, 1, 5, 1, 1, 1) == 0);
    assert(distance[0] == 3 && distance[1] == 5 && distance[2] == 5 && distance[3] == 1);
    const std::uint8_t rgb[] = {0, 0, 0, 1, 0, 0};
    std::int32_t out[4]{};
    const std::int32_t pairs[] = {-1, -1, 237, 5};
    assert(vl_sensor_labels(rgb, out, 1, 2, pairs, 2, 1) == 0);
    assert(out[0] == 237 && out[1] == 5 && out[2] == -1 && out[3] == -1);
    assert(vl_sensor_labels(rgb, out, 1, 2, pairs, 1, 1) != 0);
}
