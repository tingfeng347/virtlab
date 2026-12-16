#pragma once

#include <cstddef>
#include <cstdint>

#include "world_engine.h"

namespace virtlab::robot {

class Session;

// These are the supported controllers' logical action widths, not limits on
// the number of joints or actuators in a user-imported model.
inline constexpr int kMaxChannels = 12;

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
};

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

}  // namespace virtlab::robot

// The ABI check returns 1 for matching record sizes. Other operations return
// nullptr on success or a borrowed diagnostic valid until the next error on
// this thread. No exception or ownership of a string crosses this interface.
VL_API int vl_robot_abi(std::size_t report, std::size_t checkpoint, std::size_t observation,
                        std::size_t targets, std::size_t edit) noexcept;

// Keep a dedicated mjModel and a matching mjData alive until destroy. The
// engine callback table is copied. Flags change the model's preview options.
// A session requires serialized access. Independent sessions may run in parallel.
VL_API const char* vl_robot_create(const virtlab::Engine* engine, mjModel* model, mjData* data,
                                   int collisions, int limits, virtlab::robot::Inspection* report,
                                   virtlab::robot::Session** out) noexcept;
VL_API void vl_robot_destroy(virtlab::robot::Session* session) noexcept;
VL_API const char* vl_robot_reset(virtlab::robot::Session* s) noexcept;

// A null replacement keeps the overrides. A zero mask releases them. Time is
// in seconds, positions in radians or metres. Panda gripper is the total gap.
VL_API const char* vl_robot_step(virtlab::robot::Session* s, double seconds,
                                 const virtlab::robot::Targets* replace) noexcept;
VL_API const char* vl_robot_pose(virtlab::robot::Session* s, const virtlab::robot::JointEdit* edits,
                                 std::size_t count) noexcept;

// Provide nq + nv + nu + nsensordata + nu doubles, in this order:
// qpos, qvel, controls, sensor data, actuator forces.
VL_API const char* vl_robot_observe(const virtlab::robot::Session* s,
                                    virtlab::robot::Observation* observation, double* channels,
                                    std::size_t count) noexcept;

// Persist the checkpoint together with Inspection::state_size integration
// doubles. Match model, options and engine in the host before restoring.
VL_API const char* vl_robot_capture(const virtlab::robot::Session* s,
                                    virtlab::robot::Checkpoint* checkpoint, double* state,
                                    std::size_t count) noexcept;
VL_API const char* vl_robot_restore(virtlab::robot::Session* s,
                                    const virtlab::robot::Checkpoint* checkpoint, const double* state,
                                    std::size_t count) noexcept;

// Recorded kinematics are display-only. Restore a full checkpoint or reset
// before stepping or capturing again.
VL_API const char* vl_robot_replay(virtlab::robot::Session* s, double time, const double* qpos,
                                   std::size_t nq, const double* qvel, std::size_t nv,
                                   const double* ctrl, std::size_t nu) noexcept;

// Additional controller inspection. Use matching mjData for this model.
// The targets API validates without changing overrides when apply is zero.
VL_API const char* vl_robot_reset_controller(virtlab::robot::Session* s, mjData* data) noexcept;
VL_API const char* vl_robot_get_targets(const virtlab::robot::Session* s,
                                        virtlab::robot::Targets* out) noexcept;
VL_API const char* vl_robot_targets(virtlab::robot::Session* s, const virtlab::robot::Targets* in,
                                    int apply) noexcept;
VL_API const char* vl_robot_command(const virtlab::robot::Session* s, const mjData* data, double* out,
                                    std::size_t count) noexcept;
