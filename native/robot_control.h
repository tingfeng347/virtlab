#pragma once

#include <array>
#include <cstdint>

#include "robot_abi.h"

namespace virtlab::robot {

inline constexpr const char* kLegs[] = {"FR", "FL", "RR", "RL"};

enum class Kind { Generic, Panda, Go2 };

void validate(const Controls& spec, const Targets& targets);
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
