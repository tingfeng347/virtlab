#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "document.h"

namespace virtlab {
namespace {
using Vec = std::array<double, 3>;

Vec rgb(std::string_view hex) {
    if (hex.starts_with('#')) hex.remove_prefix(1);
    unsigned code{};
    const auto end = hex.data() + hex.size();
    require(hex.size() == 6 && std::from_chars(hex.data(), end, code, 16).ptr == end, "Invalid colour");
    return {(code >> 16) / 255.0, ((code >> 8) & 255) / 255.0, (code & 255) / 255.0};
}

Json surfaces(const std::string& key, const std::string& kind, const Json& item) {
    const std::string name = "vl_" + key;
    const auto channels = rgb(item.at("color").get_ref<const std::string&>());
    const auto tint = [&](double factor) {
        auto color = channels;
        for (auto& c : color) c = std::min(c * factor, 1.0);
        return Json::array({color[0], color[1], color[2], 1.0});
    };
    require(item.at("roughness").is_number(), "roughness");
    const double polish = 1.0 - item.at("roughness").get<double>();
    const bool table = kind == "table";
    // At the original worktop roughness, preserve the brushed aluminium finish.
    const double finish = polish / (1.0 - 0.32);
    Json base = {{"name", name},
                 {"rgba", tint(1)},
                 {"specular", table ? 0.13 * finish : 0.68 * polish},
                 {"shininess", table ? 0.65 * finish : 0.7 * polish},
                 {"texture", table           ? "vl_holes"
                             : kind == "bin" ? "vl_satin"
                                             : "vl_finish"}};
    Json result = Json::array({std::move(base)});
    if (kind == "bin") {
        for (const auto& [suffix, factor] :
             {std::pair{"_edge", 1.41}, {"_rib", 1.16}, {"_recess", 0.65}})
            result.push_back({{"name", name + suffix}, {"rgba", tint(factor)}, {"specular", 0.52}});
    }
    return result;
}

Json box(const std::string& name, const Vec& half, const Vec& offset, const Json& mass) {
    return {{"name", name}, {"half", half}, {"offset", offset}, {"mass", mass}};
}

Json container(const std::string& key, const Vec& half, double mass, double wall, double floor) {
    const auto [x, y, z] = half;
    const double w = wall * 0.5, bottom = floor * 0.5;
    require(w > 0 && wall < std::min(x, y) && bottom > 0 && bottom < z, "Empty bin cavity");

    // Solid floor plus four non-overlapping walls. The common factor of 8
    // cancels because both volumes use half dimensions. Keep multiplication
    // order stable for inertia inference in existing recordings.
    const double volume = x * y * bottom + (x * y - (x - wall) * (y - wall)) * (z - bottom);
    require(std::isfinite(volume) && volume > 0, "Invalid bin volume");
    Json parts = Json::array();
    auto piece = [&](const std::string& name, Vec size, Vec offset) {
        const double part_mass = mass * (size[0] * size[1] * size[2]) / volume;
        require(std::isfinite(part_mass) && part_mass >= 0, "Invalid bin mass");
        parts.push_back(box(key + "_" + name, size, offset, part_mass));
    };
    piece("floor", {x, y, bottom}, {0, 0, -z + bottom});
    for (int sign : {-1, 1}) {
        piece("x" + std::to_string(sign), {w, y, z - bottom}, {sign * (x - w), 0, bottom});
        piece("y" + std::to_string(sign), {x - wall, w, z - bottom}, {0, sign * (y - w), bottom});
        // Visual trim follows each wall pair; recorded geom IDs depend on it.
        parts.back()["rim"] = sign;
    }
    return parts;
}

Json rigid_body(const std::string& key, const Json& item, double wall, double floor) {
    const auto& kind = item.at("kind").get_ref<const std::string&>();
    const auto& mass = item.at("mass");
    require(mass.is_number() && mass >= 0, "mass");
    require(item.at("friction").is_number(), "friction");
    auto half = coordinates(item, "size");
    auto angles = coordinates(item, "rotation");
    Json inertia;
    if (item.contains("inertia") && !item.at("inertia").empty()) inertia = coordinates(item, "inertia");
    for (auto& v : half) {
        v *= 0.5;
        require(v > 0, "size");
    }
    for (auto& v : angles) v *= std::numbers::pi / 180;
    return {{"name", key},
            {"kind", kind},
            {"position", coordinates(item, "position")},
            {"angles", angles},
            {"half", half},
            {"joint", item.at("fixed").get<bool>() ? Json(nullptr) : Json(key + "_joint")},
            {"mass", mass},
            {"inertia", std::move(inertia)},
            {"friction", {item.at("friction"), 0.004, 0.0001}},
            {"solref", {0.006, 1}},
            {"solimp", {0.96, 0.995, 0.001}},
            {"materials", surfaces(key, kind, item)},
            {"boxes", kind == "bin" ? container(key, half, mass.get<double>(), wall, floor)
                                    : Json::array({box(key, half, {}, mass)})}};
}
}  // namespace

Json scene_model(const Json& scene, double wall, double floor) {
    require(scene.is_object(), "Expected scene objects");
    // Stable order is part of the checkpoint contract (joint and geometry indices).
    std::vector<std::pair<std::string, const Json*>> objects;
    for (const auto& [key, item] : scene.items()) {
        const auto& kind = item.at("kind");
        if (kind != "robot" && kind != "camera") objects.emplace_back(key, &item);
    }
    std::ranges::sort(objects, {}, [](const auto& pair) -> const auto& { return pair.first; });
    Json result = Json::array();
    for (const auto& [key, item] : objects) result.push_back(rigid_body(key, *item, wall, floor));
    return result;
}
}  // namespace virtlab
