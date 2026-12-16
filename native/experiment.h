#pragma once

#include "api.h"
#include <cstddef>
#include <cstdint>

// Opaque independent sessions. All input slices and callback contexts are
// borrowed synchronously. No pointers to host storage survive a call.
// Callback results are zero for success. No exception may cross this boundary.
struct VlExperiment;

enum VlExpError : int {
    VL_EXP_OK = 0,
    VL_EXP_INVALID = -1,
    VL_EXP_INTERVAL = -2,
    VL_EXP_INTERVENTION = -3,
    VL_EXP_MISSING_INPUT = -4,
    VL_EXP_COMMAND = -5,
    VL_EXP_NO_CHECKPOINT = -6,
    VL_EXP_BAD_CHECKPOINT = -7,
    VL_EXP_TERMINAL = -8,
    VL_EXP_BRANCH_INPUT = -9,
    VL_EXP_MANUAL_OFFSET = -10,
    VL_EXP_CONTROLLER = -11,
    VL_EXP_OBSERVATIONS = -12,
    VL_EXP_CLOCK = -13,
    VL_EXP_CALLBACK = -14,
    VL_EXP_BUSY = -15,
    VL_EXP_MEMORY = -16,
    VL_EXP_PENDING = -17,
    VL_EXP_ROBOT_DURATION = -18,
    VL_EXP_TIMEOUT = -19,
    VL_EXP_LIMIT = -20,
};

enum VlExpKind : int { VL_DEBUG, VL_DEMO, VL_EVALUATION, VL_BRANCH };
enum VlExpControl : int { VL_EXPERT, VL_IDLE, VL_POLICY, VL_MANUAL, VL_REPLAY };
enum VlExpChannel : unsigned {
    VL_TIME = 1, VL_JOINTS = 2, VL_EE = 4, VL_GRIP = 8, VL_PICK = 16, VL_PLACE = 32
};

struct VlExpSpec {
    double timeout;
    double interval;
    int kind;
    int control;
    unsigned observations;
    int intervention;  // A live intervention or a non-zero scripted offset.
};

// Only these settings may change after a non-evaluation session opens.
struct VlExpSettings {
    double timeout;
    double interval;
    unsigned observations;
};

struct VlExpFrame {
    std::int64_t index;
    double time;
    double duration;
    double next_checkpoint;
    int done;
    int checkpoint;
    int control;
    unsigned observations;
};

struct VlExpCheckpoint {
    std::int64_t index;
    double time;
    double frame_time;
    int complete;
};

struct VlExpOffset { double at, x, y; };
struct VlExpAction { double xyz_gap[4]; };

struct VlExpBranch {
    double at, x, y, recorded_until;
    int manual;
    std::int64_t frame_count;
    const VlExpCheckpoint* checkpoints;
    std::size_t checkpoint_count;
    const VlExpOffset* history;
    std::size_t history_count;
    // Outgoing actions only (no final action). NaN marks unavailable samples.
    const VlExpAction* replay;
    std::size_t replay_count;
};

struct VlExpHost {
    int (*policy)(void*, std::int64_t frame, VlExpAction* action);
    int (*advance)(void*, const VlExpAction* action, double* effective);
    // The action belongs to the PREVIOUS frame. Null marks an initial sample.
    int (*sample)(void*, const VlExpFrame* frame, const VlExpAction* action);
};

// On VL_EXP_OBSERVATIONS, state->observations reports the missing channels.
VL_API int vl_experiment_open(const VlExpSpec*, const VlExpBranch*, VlExperiment** out,
                              VlExpFrame* state) noexcept;
VL_API void vl_experiment_close(VlExperiment*) noexcept;
VL_API int vl_experiment_can_fork(double time, double timeout, double recorded_until,
                                  int recorded, int manual) noexcept;
// Seek exactly as a branch would. Without a cursor, return the first usable
// checkpoint so an archive can test whether any live takeover is possible.
VL_API int vl_experiment_checkpoint(const VlExpCheckpoint* points, std::size_t count,
                                    std::int64_t frames, const double* at,
                                    VlExpCheckpoint* out) noexcept;
// The start sample or a failed publication may be supplied without re-stepping.
VL_API int vl_experiment_sample(VlExperiment*, const VlExpHost*, void* context, double time) noexcept;
// Keep the next scheduled checkpoint. Its successor uses the new interval.
VL_API int vl_experiment_update(VlExperiment*, const VlExpSettings*, VlExpFrame* state) noexcept;
// One requested step or a full unattended run. The native driver synchronously
// selects each input, calls the physics host, and publishes the resulting frame.
VL_API int vl_experiment_drive(VlExperiment*, const VlExpHost*, void* context,
                               const VlExpAction* manual, int finish) noexcept;
// A synchronous policy may edit the borrowed settings during its callback.
// Validate those edits before advancing. The pointer is not retained.
VL_API int vl_experiment_drive_live(VlExperiment*, const VlExpHost*, void* context,
                                    const VlExpAction* manual, int finish,
                                    const VlExpSettings*) noexcept;
// Resolve the archive controller's outgoing action without advancing the clock.
VL_API int vl_experiment_preview(VlExperiment*, const VlExpAction* base, VlExpAction* out) noexcept;
// Return the number of expert segments, or a negative error. Storage holds the
// four possible segment ends (start is zero, then the previous end).
VL_API int vl_experiment_segments(VlExperiment*, double* ends, std::size_t capacity) noexcept;

struct VlStandPose {
    double time;
    double height;
    double quaternion_w;
    unsigned feet;  // FR, FL, RR, RL in bits 0..3.
};

struct VlStandReport {
    double end_height;
    double height_span;
    unsigned support;
    int success;
};

using VlRobotFrame = int (*)(void*, double step, int checkpoint, double* time);

// Observe frame zero without stepping, then advance at the recording rate.
// Return 1 when a verified Go2 trajectory is long enough for the formal test.
VL_API int vl_experiment_robot(double seconds, int verified_go2, VlRobotFrame, void* context) noexcept;
VL_API int vl_experiment_stand(const VlStandPose* poses, std::size_t count, VlStandReport*) noexcept;

// Training uses a leaner callback. Each tick performs one policy decision and
// physics step and returns the *measured* simulation time, never wall time.
// The Python host owns policy weights, reward shaping and random sampling.
using VlRolloutStep = int (*)(void*, double* effective);
VL_API std::int64_t vl_experiment_limit(double timeout, double frequency) noexcept;
VL_API std::int64_t vl_experiment_rollout(double time, double timeout, std::int64_t limit,
                                         VlRolloutStep, void* context) noexcept;
