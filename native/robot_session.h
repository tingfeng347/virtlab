#pragma once

#include <optional>
#include <span>
#include <string>

#include "robot_control.h"

namespace virtlab::robot {

// Plain transport records. All pointer-valued fields in Inspection refer to
// static strings or strings owned by this session, never caller-owned buffers.
struct Trial {
    int attempted{};
    int passed{};
    double duration{};
    double start_height{};
    double end_height{};
    double height_span{};
    std::uint32_t support{};
    double closed{};
    double opened{};
    double hand_displacement{};
    double input_per_metre{};
};

struct Inspection {
    const char* kind{};
    const char* warning{};
    const char* failure{};
    int visible{};
    int contact{};
    int state_size{};
    Controls controls;
    Trial trial;
};

struct Checkpoint {
    std::int64_t cycle;
    double elapsed;
    Targets targets;
};

struct Observation {
    double time;
    int contacts;
    std::uint32_t feet;
    double height;
    double gripper;
    double hand[3];
    Targets targets;
};

struct JointEdit {
    int joint;
    double position;
};

class Session {
   public:
    Session(const Engine& engine, mjModel& model, mjData& data, bool collisions, bool limits,
            Inspection& report);
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void reset();
    void step(double seconds, const Targets* replace);
    void pose(std::span<const JointEdit> positions);
    void observe(Observation& observation, std::span<double> channels) const;
    void capture(Checkpoint& checkpoint, std::span<double> state) const;
    void restore(const Checkpoint& checkpoint, std::span<const double> state);
    void replay(double time, std::span<const double> qpos, std::span<const double> qvel,
                std::span<const double> ctrl);

    void initialize_controller(mjData& data);
    void validate(const Targets& targets) const;
    void set_targets(const Targets& targets);
    [[nodiscard]] const Targets& targets() const noexcept { return targets_; }
    void command(const mjData& data, std::span<double> out) const;

   private:
    const Engine engine_;
    const mjModel& model_;
    mjData& data_;
    Kind kind_;
    int feet_[4]{};
    std::string warning_;
    std::string failure_;
    std::optional<Controller> controller_;
    Targets targets_;
    std::int64_t cycle_{};
    double elapsed_{};
    bool replay_{};

    [[nodiscard]] Trial probe();
    [[nodiscard]] std::uint32_t support() const noexcept;
    [[nodiscard]] std::int64_t boundary(double elapsed) const;
};

}  // namespace virtlab::robot
