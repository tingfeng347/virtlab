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

template <class Real>
Json surfaces(const std::string& key, const std::string& kind, const Json& item) {
    const std::string name = "vl_" + key;
    const auto channels = rgb(item.at("color").get_ref<const std::string&>());
    const auto tint = [&](double factor) {
        auto color = channels;
        for (auto& c : color) c = std::min(c * factor, 1.0);
        return Json::array({color[0], color[1], color[2], 1.0});
    };
    require(item.at("roughness").is_number(), "roughness");
    const Real polish = Real(1) - item.at("roughness").get<Real>();
    const bool table = kind == "table";
    // At the original worktop roughness, preserve the brushed aluminium finish.
    const Real finish = polish / Real(1.0 - 0.32);
    require(std::isfinite(polish) && (!table || std::isfinite(finish)), "roughness");
    Json base = {{"name", name},
                 {"rgba", tint(1)},
                 {"specular", table ? Real(0.13) * finish : Real(0.68) * polish},
                 {"shininess", table ? Real(0.65) * finish : Real(0.7) * polish},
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

template <class Real>
Json container(const std::string& key, const Vec& half, double mass, double wall, double floor) {
    const Real x = half[0], y = half[1], z = half[2];
    // Unmodified dimensions in the MJCF retain their supplied precision.
    // Expressions involving the editable size use its NumPy scalar precision.
    const double w = wall * 0.5, bottom = floor * 0.5;
    require(w > 0 && wall < std::min(x, y) && bottom > 0 && bottom < z, "Empty bin cavity");

    // Solid floor plus four non-overlapping walls. The common factor of 8
    // cancels because both volumes use half dimensions. Keep multiplication
    // order stable for inertia inference in existing recordings.
    const Real dx = x - Real(wall), dy = y - Real(wall), dz = z - Real(bottom);
    const Real volume = x * y * Real(bottom) + (x * y - dx * dy) * dz;
    require(std::isfinite(volume) && volume > 0, "Invalid bin volume");
    Json parts = Json::array();
    auto piece = [&](const std::string& name, Vec size, Vec offset) {
        const Real part_mass = Real(mass) * (Real(size[0]) * Real(size[1]) * Real(size[2])) / volume;
        require(std::isfinite(part_mass) && part_mass >= 0, "Invalid bin mass");
        parts.push_back(box(key + "_" + name, size, offset, part_mass));
    };
    piece("floor", {x, y, bottom}, {0, 0, -dz});
    for (int sign : {-1, 1}) {
        piece("x" + std::to_string(sign), {w, y, dz}, {sign * (x - Real(w)), 0, bottom});
        piece("y" + std::to_string(sign), {dx, w, dz}, {0, sign * (y - Real(w)), bottom});
        // Visual trim follows each wall pair; recorded geom IDs depend on it.
        parts.back()["rim"] = sign;
    }
    return parts;
}

Json rigid_body(const std::string& key, const Json& item, double wall, double floor,
                const Json& single) {
    const auto& kind = item.at("kind").get_ref<const std::string&>();
    const auto& mass = item.at("mass");
    require(mass.is_number() && mass >= 0, "mass");
    require(item.at("friction").is_number(), "friction");
    auto half = coordinates(item, "size");
    auto angles = coordinates(item, "rotation");
    Json inertia;
    if (item.contains("inertia") && !item.at("inertia").empty()) inertia = coordinates(item, "inertia");
    // Array and scalar dtypes are independent. A float32 rotation must not
    // lower the precision of the dimensions, material, or vice versa.
    const bool size32 = single.value("size", false);
    const bool angle32 = single.value("rotation", false);
    const bool polish32 = single.value("roughness", false);
    for (auto& v : half) {
        v = size32 ? float(v) * 0.5f : v * 0.5;
        require(v > 0 && std::isfinite(v), "size");
    }
    constexpr double rad = std::numbers::pi / 180;
    for (auto& v : angles) {
        v = angle32 ? float(v) * float(rad) : v * rad;
        require(std::isfinite(v), "rotation");
    }
    const auto cavity = size32 ? container<float> : container<double>;
    const auto materials = polish32 ? surfaces<float> : surfaces<double>;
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
            {"materials", materials(key, kind, item)},
            {"boxes", kind == "bin" ? cavity(key, half, mass.get<double>(), wall, floor)
                                    : Json::array({box(key, half, {}, mass)})}};
}
}  // namespace

Json scene_model(const Json& request) {
    const auto& scene = request.at("scene");
    const auto wall = request.at("wall").get<double>(), floor = request.at("floor").get<double>();
    const Json empty = Json::object();
    const auto& precision = request.contains("float32") ? request.at("float32") : empty;
    require(scene.is_object() && precision.is_object(), "Expected scene objects");
    // Stable order is part of the checkpoint contract (joint and geometry indices).
    std::vector<std::pair<std::string, const Json*>> objects;
    for (const auto& [key, item] : scene.items()) {
        const auto& kind = item.at("kind");
        if (kind != "robot" && kind != "camera") objects.emplace_back(key, &item);
    }
    std::ranges::sort(objects, {}, [](const auto& pair) -> const auto& { return pair.first; });
    Json result = Json::array();
    for (const auto& [key, item] : objects) {
        const auto& single = precision.contains(key) ? precision.at(key) : empty;
        result.push_back(rigid_body(key, *item, wall, floor, single));
    }
    return result;
}
}  // namespace virtlab
