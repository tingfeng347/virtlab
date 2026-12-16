#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace virtlab {

// Both the import probe and the recorded Go2 task require the same four feet
// to support the body throughout the hold. Each caller selects its own window
// and pose sampling cadence. The probe only checks orientation at the end.
class StandCheck {
public:
    explicit StandCheck(double initial_height) noexcept
        : threshold_(std::max(0.26, initial_height + 0.10)),
          upright_(std::isfinite(initial_height)) {}

    void sample(double height, std::uint32_t feet, double quaternion_w) noexcept {
        min_ = std::min(min_, height);
        max_ = std::max(max_, height);
        support_ &= feet;
        upright_ = upright_ && std::isfinite(height) && std::isfinite(quaternion_w)
                   && std::abs(quaternion_w) > 0.97;
    }

    [[nodiscard]] bool passed() const noexcept {
        return upright_ && min_ > threshold_ && height_span() < 0.01 && support_ == 0xF;
    }

    [[nodiscard]] std::uint32_t support() const noexcept { return support_; }
    [[nodiscard]] double height_span() const noexcept {
        return max_ >= min_ ? max_ - min_ : std::numeric_limits<double>::infinity();
    }

private:
    double threshold_;
    double min_ = std::numeric_limits<double>::infinity();
    double max_ = -std::numeric_limits<double>::infinity();
    std::uint32_t support_ = 0xF;
    bool upright_;
};

}  // namespace virtlab
