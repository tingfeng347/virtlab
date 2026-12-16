// End-to-end host with no Python interpreter or Qt. The known tabletop
// model is compiled once by the fixture, not by this process. A failed run
// is replayed exactly, then forked with a four-centimetre correction.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "experiment.h"
#include "world.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
using namespace virtlab::panda;

// The Windows wheel has no import library. The macOS wheel uses a
// framework install name even in a flat directory. Load the actual module
// once, then pass its functions to the core, just like the desktop host.
class Backend {
#ifdef _WIN32
    HMODULE handle;
#else
    void* handle;
#endif
   public:
    explicit Backend(const std::filesystem::path& path) {
#ifdef _WIN32
        handle = LoadLibraryExW(path.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
        if (!handle) throw std::runtime_error("Cannot load MuJoCo library");
    }
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    ~Backend() {
#ifdef _WIN32
        FreeLibrary(handle);
#else
        dlclose(handle);
#endif
    }
    template <class Function>
    Function get(const char* name) const {
#ifdef _WIN32
        auto address = GetProcAddress(handle, name);
#else
        auto address = dlsym(handle, name);
#endif
        if (!address) throw std::runtime_error(std::string("Missing MuJoCo function ") + name);
        return reinterpret_cast<Function>(address);
    }
};

struct Context {
    World* world;
    Observation observation{};
    VlExpCheckpoint saved{};
    Checkpoint controller{};
    std::vector<double> state;
    std::array<Observation, 501> frames{};
    std::int64_t samples = 0;
    bool compare = false;
    bool recording = false;
};

int policy(void* user, std::int64_t, VlExpAction* action) {
    const auto& t = *static_cast<Context*>(user);
    const auto& o = t.observation;
    constexpr double pick[] = {0, 0}, place[] = {0, -0.094};
    vl_panda_expert(o.time, o.pick, o.place, pick, place, action->xyz_gap);
    return 0;
}

int advance(void* user, const VlExpAction* action, double* time) {
    auto& t = *static_cast<Context*>(user);
    int status = vl_panda_step(t.world, action->xyz_gap, 4, &t.observation);
    *time = t.observation.time;
    return status;
}

int sample(void* user, const VlExpFrame* frame, const VlExpAction*) {
    auto& t = *static_cast<Context*>(user);
    if (frame->index < 0 || static_cast<std::size_t>(frame->index) >= t.frames.size()) return 1;
    auto& f = t.frames[frame->index];
    if (frame->time != t.observation.time) return 1;
    ++t.samples;
    if (t.compare) {
        const auto& current = t.observation;
        if (f.time != current.time || f.gap != current.gap ||
            !std::equal(f.joints, f.joints + 9, current.joints) ||
            !std::equal(f.ee, f.ee + 3, current.ee) ||
            !std::equal(f.action, f.action + 4, current.action))
            return 1;
    }
    if (t.recording) {
        f = t.observation;
        if (frame->checkpoint && std::abs(frame->time - 3.8) < 1e-8) {
            t.saved = {frame->index, frame->time, f.time, 1};
            return vl_panda_snapshot(t.world, &t.controller, t.state.data(), int(t.state.size()));
        }
    }
    return 0;
}

enum class Trial { Original, Replay, Corrected };

int run(Context& t, Trial trial) {
    const bool original = trial == Trial::Original;
    const bool correct = trial == Trial::Corrected;
    t.samples = 0;
    t.recording = original;
    t.compare = !original && !correct;
    VlExpSpec spec{10, 0.2, original ? VL_DEBUG : VL_BRANCH, VL_EXPERT, VL_TIME | VL_PICK | VL_PLACE, 1};
    VlExpBranch b{};
    b.at = 3.8;
    b.y = correct ? 0.04 : 0;
    b.frame_count = 501;
    b.checkpoints = &t.saved;
    b.checkpoint_count = 1;
    VlExperiment* instance = nullptr;
    VlExpFrame frame{};
    int result = vl_experiment_open(&spec, original ? nullptr : &b, &instance, &frame);
    if (result) return result;
    std::unique_ptr<VlExperiment, decltype(&vl_experiment_close)> session(instance, vl_experiment_close);
    VlExpHost host{policy, advance, sample};
    if (!original && vl_panda_restore(t.world, &t.controller, t.state.data(), int(t.state.size())))
        return 1;
    vl_panda_observe(t.world, &t.observation);
    if (original && vl_experiment_sample(instance, &host, &t, 0)) return 2;
    if (vl_experiment_drive(instance, &host, &t, nullptr, 1)) return 3;
    Evaluation grade{};
    auto reason = vl_panda_score(t.world, &grade);
    std::printf("%s: %s, steps=%lld, checkpoint=%.2f\n",
                original  ? "original"
                : correct ? "fork"
                          : "replay",
                reason, static_cast<long long>(vl_panda_cycle(t.world)), t.saved.time);
    return grade.completed != correct || t.saved.index != 190 || vl_panda_cycle(t.world) != 500 ||
           t.samples != (original ? 501 : 310) ||
           std::string_view(reason) != (correct ? "success" : "rim_collision");
}

int exercise(const Backend& backend, const char* scene_path, double shift) {
#define MJ_FN(name) backend.get<decltype(&name)>(#name)
    if (MJ_FN(mj_version)() != vl_version()) throw std::runtime_error("MuJoCo ABI mismatch");
    const virtlab::Engine engine{MJ_FN(mj_step),
                                 MJ_FN(mj_forward),
                                 MJ_FN(mj_stateSize),
                                 MJ_FN(mj_getState),
                                 MJ_FN(mj_setState),
                                 MJ_FN(mj_resetData),
                                 MJ_FN(mj_resetDataKeyframe),
                                 MJ_FN(mj_name2id),
                                 MJ_FN(mj_setConst),
                                 MJ_FN(mj_kinematics),
                                 MJ_FN(mj_comPos),
                                 MJ_FN(mj_jac)};
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> m(MJ_FN(mj_loadModel)(scene_path, nullptr),
                                                          MJ_FN(mj_deleteModel));
    if (!m) return 2;
    auto make_data = MJ_FN(mj_makeData);
    auto delete_data = MJ_FN(mj_deleteData);
#undef MJ_FN
    std::unique_ptr<mjData, decltype(&mj_deleteData)> d(make_data(m.get()), delete_data);
    std::unique_ptr<mjData, decltype(&mj_deleteData)> scratch(make_data(m.get()), delete_data);
    if (!d || !scratch) return 3;
    std::vector<double> jacobian(6 * m->nv);
    std::vector<std::uint8_t> flags(m->ngeom * m->ngeom);
    std::uint8_t events = 0;
    double work = 0;
    Drive* raw = nullptr;
    if (vl_panda_drive(&engine, m.get(), scratch.get(), jacobian.data(), nullptr, &raw)) return 4;
    std::unique_ptr<Drive, decltype(&vl_panda_drive_delete)> drive(raw, vl_panda_drive_delete);
    if (vl_panda_contacts(&engine, m.get(), flags.data(), flags.size())) return 5;
    World* handle = nullptr;
    if (vl_panda_world(drive.get(), m.get(), d.get(), flags.data(), int(flags.size()), &events, &work,
                       &handle))
        return 6;
    std::unique_ptr<World, decltype(&vl_panda_world_delete)> world(handle, vl_panda_world_delete);
    Parameters params{0.002, 50, -9.81, 0.5, 10, 1};
    Layout scene{
        {{0.02, 0.02, 0.02}, {0.12, 0.09, 0.05}, 0.008, 0.008}, {0.39, 0, 0.02}, {0.53, -0.22, 0.05}, 0};
    scene.cube[0] += shift;
    scene.bin[0] -= shift;
    double noise[4] = {};
    if (vl_panda_reset(handle, &params, &scene, noise)) return 7;
    Context t{};
    t.world = handle;
    t.state.resize(vl_state_size(&engine, m.get()));
    for (auto trial : {Trial::Original, Trial::Replay, Trial::Corrected}) {
        if (int status = run(t, trial)) {
            std::fprintf(stderr, "Native trial %d failed at cycle %lld (code %d)\n",
                         static_cast<int>(trial), static_cast<long long>(vl_panda_cycle(handle)),
                         status);
            return 8;
        }
    }
    // The corrected run completed after one second. An invalid batch cannot
    // change its verdict, then changing only the deadline takes effect now.
    Evaluation verdict{};
    auto score = [&] { return std::string_view(vl_panda_score(handle, &verdict)); };
    Edit edit{};
    edit.frequency = 50;
    edit.stable_time = 0.5;
    edit.timeout = 1;
    edit.release_in_bin = 1;
    Geometry bad{};
    edit.bounds = &bad;
    if (vl_panda_edit(handle, &edit) != -13 || score() != "success") return 9;
    edit.bounds = nullptr;
    if (vl_panda_edit(handle, &edit) || score() != "timeout") return 10;
    if (vl_panda_cycle(handle) != 500) return 11;
    return 0;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 && argc != 4) return 1;
    if (vl_platform_abi() != VL_PLATFORM_ABI) throw std::runtime_error("VirtLab ABI mismatch");
    Backend backend(std::filesystem::absolute(argv[1]));
    if (argc == 3) return exercise(backend, argv[2], 0);
    if (std::string_view(argv[3]) != "--parallel") return 1;
    // Share the MuJoCo module, never the mutable model, drive or scratch
    // buffers. Both layouts must reproduce their own checkpoint exactly.
    auto first = std::async(std::launch::async, [&] { return exercise(backend, argv[2], -0.004); });
    const int second = exercise(backend, argv[2], 0.004);
    return first.get() || second;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 9;
}
