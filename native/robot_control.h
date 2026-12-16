#pragma once

#include <array>
#include <cstdint>

#include "world_engine.h"

namespace virtlab::robot {

// These are the supported controllers' logical action widths, not limits on
// the number of joints or actuators in a user-imported model.
inline constexpr int kMaxChannels = 12;
inline constexpr const char* kLegs[] = {"FR", "FL", "RR", "RL"};

enum class Kind { Generic, Panda, Go2 };

// Plain records also used by the C interface. Bit i is a named action override
// in controller order; actuator addresses may differ between MJCF files.
struct Targets {
    std::uint32_t mask{};
    double value[kMaxChannels]{};

    [[nodiscard]] double get(int i, double fallback) const noexcept {
        return (mask & (1u << i)) ? value[i] : fallback;
    }
};

struct Binding {
    const char* name;
    int actuator;
    double lower;
    double upper;
};

struct Controls {
    const char* name{};
    int count{};
    double input_per_metre{1};
    Binding channel[kMaxChannels]{};

    void validate(const Targets& targets) const;
};

Kind identify(const Engine& engine, const mjModel& model);

// Conventionally named controls, verified against the compiled transmissions.
// The model and engine must outlive this object.
class Controller {
   public:
    Controller(const Engine& engine, const mjModel& model, Kind kind);

    [[nodiscard]] const Controls& controls() const noexcept { return controls_; }
    void initialize(mjData& data) const;
    void command(const mjData& data, const Targets& targets, double* controls) const noexcept;
    [[nodiscard]] double opening(const mjData& data) const noexcept;
    [[nodiscard]] const double* hand_position(const mjData& data) const noexcept;

   private:
    const Engine& engine_;
    const mjModel& model_;
    Kind kind_;
    Controls controls_;
    int qpos_[kMaxChannels]{};
    int dof_[kMaxChannels]{};
    int feet_[4]{};
    int hand_{};

    void bind_go2();
    void bind_panda();
    void bind_gripper();
    int joint(const char* name, mjtJoint kind, std::array<double, 3> axis, double first,
              double last) const;
    int motor(int joint, const char* name, const char* expected) const;
};

}  // namespace virtlab::robot
