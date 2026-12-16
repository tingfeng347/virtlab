// Narrow C boundary for the asset host. No Python callbacks in the physics loop.
#include "robot_abi.h"

#include <cstdio>
#include <exception>
#include <stdexcept>

#include "robot_session.h"

namespace {
using namespace virtlab::robot;

// The caller converts the message to a host string upon return. No cross-heap
// allocation, including when native construction fails before a session exists.
template <class Operation>
const char* checked(Operation operation) noexcept {
    try {
        operation();
        return nullptr;
    } catch (const std::exception& error) {
        static thread_local char message[1024];
        std::snprintf(message, sizeof(message), "%s", error.what());
        return message;
    } catch (...) {
        return "Unknown robot runtime failure";
    }
}

template <class T>
std::span<T> buffer(T* ptr, std::size_t count) {
    if (!ptr && count) throw std::invalid_argument("Missing robot buffer");
    return {ptr, count};
}
}  // namespace

VL_API int vl_robot_abi(std::size_t report, std::size_t checkpoint, std::size_t observation,
                        std::size_t targets, std::size_t edit) noexcept {
    return report == sizeof(Inspection) && checkpoint == sizeof(Checkpoint) &&
           observation == sizeof(Observation) && targets == sizeof(Targets) && edit == sizeof(JointEdit);
}

VL_API const char* vl_robot_create(const virtlab::Engine* engine, mjModel* model, mjData* data,
                                   int collisions, int limits, Inspection* report,
                                   Session** out) noexcept {
    if (!engine || !model || !data || !report || !out) return "Missing robot or engine";
    *out = nullptr;
    if (!engine->step || !engine->forward || !engine->state_size || !engine->get_state ||
        !engine->set_state || !engine->reset_data || !engine->name_to_id ||
        (model->nkey && !engine->reset_data_keyframe))
        return "Incomplete MuJoCo callback table";
    return checked([&] { *out = new Session(*engine, *model, *data, collisions, limits, *report); });
}

VL_API void vl_robot_destroy(Session* session) noexcept { delete session; }

VL_API const char* vl_robot_reset(Session* s) noexcept {
    if (!s) return "Missing robot";
    return checked([&] { s->reset(); });
}

VL_API const char* vl_robot_step(Session* s, double seconds, const Targets* replace) noexcept {
    if (!s) return "Missing robot";
    return checked([&] { s->step(seconds, replace); });
}

VL_API const char* vl_robot_pose(Session* s, const JointEdit* edits, std::size_t count) noexcept {
    if (!s) return "Missing robot";
    return checked([&] { s->pose(buffer(edits, count)); });
}

VL_API const char* vl_robot_observe(const Session* s, Observation* observation, double* channels,
                                    std::size_t count) noexcept {
    if (!s || !observation) return "Missing robot or observation";
    return checked([&] { s->observe(*observation, buffer(channels, count)); });
}

VL_API const char* vl_robot_capture(const Session* s, Checkpoint* checkpoint, double* state,
                                    std::size_t count) noexcept {
    if (!s || !checkpoint) return "Missing robot or checkpoint";
    return checked([&] { s->capture(*checkpoint, buffer(state, count)); });
}

VL_API const char* vl_robot_restore(Session* s, const Checkpoint* checkpoint, const double* state,
                                    std::size_t count) noexcept {
    if (!s || !checkpoint) return "Missing robot or checkpoint";
    return checked([&] { s->restore(*checkpoint, buffer(state, count)); });
}

VL_API const char* vl_robot_replay(Session* s, double time, const double* qpos, std::size_t nq,
                                   const double* qvel, std::size_t nv, const double* ctrl,
                                   std::size_t nu) noexcept {
    if (!s) return "Missing robot";
    return checked([&] { s->replay(time, buffer(qpos, nq), buffer(qvel, nv), buffer(ctrl, nu)); });
}

VL_API const char* vl_robot_reset_controller(Session* s, mjData* data) noexcept {
    if (!s || !data) return "Missing robot or data";
    return checked([&] { s->initialize_controller(*data); });
}

VL_API const char* vl_robot_get_targets(const Session* s, Targets* out) noexcept {
    if (!s || !out) return "Missing robot or targets";
    *out = s->targets();
    return nullptr;
}

VL_API const char* vl_robot_targets(Session* s, const Targets* in, int apply) noexcept {
    if (!s || !in) return "Missing robot or targets";
    return checked([&] {
        if (apply)
            s->set_targets(*in);
        else
            s->validate(*in);
    });
}

VL_API const char* vl_robot_command(const Session* s, const mjData* data, double* out,
                                    std::size_t count) noexcept {
    if (!s || !data) return "Missing robot or data";
    return checked([&] { s->command(*data, buffer(out, count)); });
}
