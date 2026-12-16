// The scene contract is available to non-Python hosts through the project ABI.
#include <cassert>
#include <cmath>
#include <numbers>

#include "document.h"
#include "project.h"

using virtlab::Json;

namespace {
Json compile(const Json& scene, int expected = 0, double wall = 0.006, double floor = 0.01,
             const Json& precision = nullptr) {
    Json request = {{"op", "scene_model"}, {"scene", scene}, {"wall", wall}, {"floor", floor}};
    if (!precision.is_null()) request["float32"] = precision;
    const auto input = request.dump();
    char* data = nullptr;
    std::size_t size = 0;
    const auto code = vl_project_command(input.data(), input.size(), &data, &size);
    assert(code == expected && data && size);
    std::string result(data, size);
    vl_project_free(data);
    return code ? Json(nullptr) : Json::parse(result);
}
}  // namespace

int main() {
    const Json body = {{"kind", "box"},         {"size", {0.25, 0.2, 0.1}},
                       {"position", {1, 2, 3}}, {"rotation", {0, 90, -180}},
                       {"color", "#AAff00"},    {"fixed", false},
                       {"mass", 0.36},          {"friction", 0.72},
                       {"roughness", 0.5}};
    Json bin = body, cube = body;
    bin["kind"] = "bin";
    bin["fixed"] = true;
    cube["inertia"] = {0.004, 0.005, 0.006};

    const Json scene = {
        {"cube", cube}, {"camera", {{"kind", "camera"}}}, {"bin", bin}, {"panda", {{"kind", "robot"}}}};
    const auto result = compile(scene);
    assert(result.size() == 2);
    const auto& movable = result.at(1);
    assert(movable.at("name") == "cube" && movable.at("joint") == "cube_joint");
    assert(movable.at("angles") == Json::array({0, std::numbers::pi / 2, -std::numbers::pi}));
    assert(movable.at("inertia") == cube.at("inertia"));
    assert(movable.at("boxes").size() == 1);
    assert(movable.at("friction") == Json::array({0.72, 0.004, 0.0001}));

    const auto& fixed = result.at(0);
    assert(fixed.at("joint").is_null() && fixed.at("inertia").is_null());
    const auto& surfaces = fixed.at("materials");
    assert(surfaces.size() == 4 && surfaces.at(0).at("texture") == "vl_satin");
    assert(surfaces.at(0).at("rgba") == Json::array({170.0 / 255, 1, 0, 1}));
    assert(surfaces.at(1).at("rgba").at(1) == 1);

    const auto& parts = fixed.at("boxes");
    assert(parts.size() == 5 && parts.at(0).at("name") == "bin_floor");
    assert(parts.at(0).at("half") == Json::array({0.125, 0.1, 0.005}));
    assert(parts.at(1).at("half").at(0) == 0.003);
    assert(parts.at(2).at("rim") == -1 && parts.at(4).at("rim") == 1);
    double total = 0;
    for (const auto& part : parts) total += part.at("mass").get<double>();
    assert(std::abs(total - 0.36) < 1e-15);

    const Json precision = {{"cube", {{"rotation", true}}}, {"bin", {{"size", true}}}};
    const auto typed = compile(scene, 0, 0.006, 0.01, precision);
    assert(typed.at(1).at("angles").at(1) == float(std::numbers::pi / 2));
    assert(typed.at(1).at("boxes") == movable.at("boxes"));
    assert(typed.at(0).at("boxes").at(0).at("half") == Json::array({0.125, float(0.1), 0.005}));
    compile(scene, 1, 0.006, 0.01, Json::array());
    compile(scene, 1, 0.006, 0.01, {{"bin", {{"size", "true"}}}});
    auto oversized = scene;
    oversized["cube"]["rotation"] = {0, 1e250, 0};
    compile(oversized, 1, 0.006, 0.01, precision);

    compile(scene, 1, 0.1);
    compile(scene, 1, 0.006, 0.1);
    compile(Json::array(), 1);
    auto degenerate = scene;
    degenerate["bin"]["size"] = {1e250, 1e240, 1e200};
    compile(degenerate, 1);
    degenerate = scene;
    degenerate["cube"]["color"] = "#0022gh";
    compile(degenerate, 1);
    for (auto key : {"size", "rotation", "position", "inertia"}) {
        auto malformed = scene;
        malformed["bin"][key] = {1, 2};
        compile(malformed, 1);
        malformed["bin"][key] = {1, true, 3};
        compile(malformed, 1);
    }
    for (auto key : {"fixed", "mass", "roughness", "color", "friction"}) {
        auto malformed = scene;
        malformed["cube"][key] = nullptr;
        compile(malformed, 1);
    }
    assert(compile(scene) == result);
}
