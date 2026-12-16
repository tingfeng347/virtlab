#include "project.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <new>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "document.h"

namespace {
using virtlab::Conflict;
using virtlab::Denied;
using virtlab::Json;
using virtlab::one_of;
using virtlab::require;
using Vec = std::array<double, 3>;

bool bounded(const Json& v, double lo, double hi) {
    return v.is_number() && lo <= v.get<double>() && v.get<double>() <= hi;
}

Json simulation(Json defaults, const Json& patch) {
    constexpr auto error = "Invalid simulation defaults";
    if (!patch.is_null()) {
        require(patch.is_object(), error);
        defaults.update(patch);
    }
    require(defaults.size() == 3 && bounded(defaults.at("timestep"), 0.0001, 0.01) &&
                bounded(defaults.at("frequency"), 1, 500) && bounded(defaults.at("gravity"), -100, 100),
            error);
    require(defaults.at("frequency").get<double>() * defaults.at("timestep").get<double>() <= 1,
            "物理步长不能超过控制周期");
    return defaults;
}

Json protocol(Json current, const Json& patch) {
    require(patch.is_object(), "Unknown protocol fields");
    for (const auto& [key, value] : patch.items()) {
        require(one_of(key, {"timeout", "stable_time", "observations"}), "Unknown protocol fields");
        current[key] = value;
    }
    const auto& stable = current.at("stable_time");
    const auto& timeout = current.at("timeout");
    require(stable.is_number() && timeout.is_number() && stable.get<double>() > 0 &&
                stable.get<double>() < timeout.get<double>() && timeout.get<double>() <= 120,
            "Require 0 < stability window < time limit ≤ 120 s");
    const auto& obs = current.at("observations");
    require(obs.is_array(), "Invalid observation list");
    std::set<std::string> seen;
    for (const auto& item : obs) {
        require(item.is_string() &&
                    one_of(item.get_ref<const std::string&>(),
                           {"time", "joints", "ee", "grip", "pick", "place"}) &&
                    seen.insert(item.get<std::string>()).second,
                "Invalid observation list");
    }
    return current;
}

bool identifier(const std::string& key) {
    auto alpha = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
    if (key.empty() || key.size() > 64 || !alpha(key.front()) ||
        one_of(key, {"project", "arm", "base", "gripper", "robot", "world", "floor"}))
        return false;
    return std::all_of(key.begin(), key.end(),
                       [&](char c) { return alpha(c) || ('0' <= c && c <= '9') || c == '_'; });
}

Vec vector3(const Json& item, const std::string& field) {
    require(item.contains(field), field);
    const auto& v = item.at(field);
    require(v.is_array() && v.size() == 3, field);
    Vec result{};
    for (int i = 0; i < 3; ++i) {
        require(v.at(i).is_number(), field);
        result[i] = v.at(i).get<double>();
        require(field == "inertia" ? result[i] > 0 : std::abs(result[i]) < 10000, field);
    }
    return result;
}

// MuJoCo MJCF lowercase "xyz" denotes intrinsic rotations (Rx Ry Rz).
// Project the oriented half-edges onto the three world axes.
Vec extents(const Vec& rotation, const Vec& size) {
    constexpr double rad = std::numbers::pi / 180;
    const auto cx = std::cos(rotation[0] * rad), sx = std::sin(rotation[0] * rad);
    const auto cy = std::cos(rotation[1] * rad), sy = std::sin(rotation[1] * rad);
    const auto cz = std::cos(rotation[2] * rad), sz = std::sin(rotation[2] * rad);
    const Vec axes[] = {{cy * cz, -cy * sz, sy},
                        {sx * sy * cz + cx * sz, cx * cz - sx * sy * sz, -sx * cy},
                        {sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy}};
    Vec half{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) half[i] += std::abs(axes[i][j]) * size[j] * 0.5;
    return half;
}

struct Bounds {
    std::string key;
    Vec position;
    Vec half;
};

struct Diagnostics {
    Json errors = Json::array();
    bool invalid = false;
};

// JSON has already validated UTF-8. Match str.strip() for names entered
// through the desktop, including full-width spaces from a Chinese IME.
bool has_text(std::string_view text) {
    constexpr std::string_view spaces[] = {"\u0085", "\u00a0", "\u1680", "\u2000", "\u2001",
                                           "\u2002", "\u2003", "\u2004", "\u2005", "\u2006",
                                           "\u2007", "\u2008", "\u2009", "\u200a", "\u2028",
                                           "\u2029", "\u202f", "\u205f", "\u3000"};
    while (!text.empty()) {
        const auto c = static_cast<unsigned char>(text.front());
        if (c < 128) {
            if (!(9 <= c && c <= 13) && !(28 <= c && c <= 32)) return true;
            text.remove_prefix(1);
        } else {
            auto match = std::ranges::find_if(spaces, [&](auto s) { return text.starts_with(s); });
            if (match == std::end(spaces)) return true;
            text.remove_prefix(match->size());
        }
    }
    return false;
}

void check_object(const std::string& key, const Json& item, std::vector<Bounds>& bounds) {
    require(identifier(key), "id");
    const auto name = item.value("name", "");
    const auto kind = item.value("kind", "");
    require(has_text(name) && one_of(kind, {"table", "box", "camera", "robot", "bin"}), "name / kind");
    const auto color = item.value("color", "");
    require(color.size() == 7 && color.front() == '#' &&
                color.find_first_not_of("0123456789abcdefABCDEF", 1) == std::string::npos &&
                item.contains("fixed") && item.at("fixed").is_boolean(),
            "color / fixed");
    const Vec size = vector3(item, "size");
    const Vec position = vector3(item, "position");
    const Vec rotation = vector3(item, "rotation");
    const double minimum = *std::min_element(size.begin(), size.end());
    require(minimum >= 1e-4 && (kind != "bin" || minimum > 0.02), "size");
    require(item.contains("mass") && bounded(item.at("mass"), 0, 1e6) && item.at("mass") > 0 &&
                item.contains("friction") && bounded(item.at("friction"), 0, 100) &&
                item.at("friction") < 100 && item.contains("roughness") &&
                bounded(item.at("roughness"), 0, 1),
            "mass / friction / roughness");
    if (item.contains("inertia")) {
        Vec inertia = vector3(item, "inertia");
        std::sort(inertia.begin(), inertia.end());
        require(inertia[2] <= inertia[0] + inertia[1], "inertia");
    }
    if (one_of(kind, {"box", "bin", "table"}))
        bounds.push_back({key, position, extents(rotation, size)});
}

Diagnostics validate(const Json& scene, bool allow_overlap = false) {
    require(scene.is_object(), "Expected scene objects");
    Diagnostics result;
    std::vector<Bounds> bounds;
    for (const auto& [key, item] : scene.items()) {
        try {
            check_object(key, item, bounds);
        } catch (const std::exception& e) {
            result.errors.push_back(key + " · " + e.what());
            result.invalid = true;
        }
    }
    if (allow_overlap) return result;
    for (const auto& a : bounds) {
        for (const auto& b : bounds) {
            if (a.key >= b.key) continue;
            double overlap = std::numeric_limits<double>::infinity();
            Vec center{};
            for (int i = 0; i < 3; ++i) {
                overlap =
                    std::min(overlap, a.half[i] + b.half[i] - std::abs(a.position[i] - b.position[i]));
                center[i] = (std::max(a.position[i] - a.half[i], b.position[i] - b.half[i]) +
                             std::min(a.position[i] + a.half[i], b.position[i] + b.half[i])) *
                            0.5;
            }
            if (overlap <= 1e-6) continue;
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << a.key << " ↔ " << b.key << " · 包围盒相交 " << std::fixed << std::setprecision(1)
                << 1000 * overlap << " mm · 重叠中心 XYZ (" << std::setprecision(4);
            for (int i = 0; i < 3; ++i)
                out << (i ? ", " : "") << (std::abs(center[i]) < 0.00005 ? 0.0 : center[i]);
            result.errors.push_back(out.str() + ") m");
        }
    }
    return result;
}

Json repair(Json scene) {
    Json changed = Json::object();
    for (auto& [key, item] : scene.items()) {
        Json patch = Json::object();
        if (!item.contains("mass") || item.at("mass").is_null() || item.at("mass") == 0) {
            const auto size = vector3(item, "size");
            patch["mass"] = size[0] * size[1] * size[2] * 1000.0;
        }
        if (!item.contains("friction") || item.at("friction").is_null()) patch["friction"] = 0.6;
        if (item.contains("inertia") && item.at("inertia").empty()) {
            const auto [a, b, c] = vector3(item, "size");
            const auto mass = (patch.contains("mass") ? patch : item).at("mass").get<double>();
            patch["inertia"] = {mass * (b * b + c * c) / 12, mass * (a * a + c * c) / 12,
                                mass * (a * a + b * b) / 12};
        }
        if (!patch.empty()) {
            item.update(patch);
            changed[key] = std::move(patch);
        }
    }
    return Json::array({std::move(scene), std::move(changed)});
}

void check_revision(const Json& request, const Json& state, const char* message) {
    if (!request.at("base").is_null() && request.at("base") != state.at("revision"))
        throw Conflict(message);
}

Json estimates() { return {{"mass", "estimated"}, {"friction", "estimated"}, {"inertia", "estimated"}}; }

Json create(const Json& request) {
    const auto& scene = request.at("scene");
    Json sources = Json::object();
    for (const auto& [key, item] : scene.items()) sources[key] = estimates();
    return {{"scene", scene},
            {"sources", sources},
            {"protected", Json::array()},
            {"protocol", request.at("protocol")},
            {"reward", Json::object()},
            {"robot", nullptr},
            {"simulation", simulation(request.at("defaults"), request.at("simulation"))}};
}

// Never modify a live revision. Every caller, including an Agent applying a
// prior proposal, builds a new plan against the most recent immutable state.
Json plan(const Json& request) {
    const auto actor = request.at("actor").get<std::string>();
    const bool human = actor == "human";
    if (!human && actor != "modeler") throw Denied(actor);
    auto state = request.at("state");
    check_revision(request, state, "场景已更新，请重新预览");
    const auto& changes = request.at("changes");
    require(changes.is_object(), "Expected an object of scene edits");
    auto& scene = state.at("scene");
    auto& sources = state.at("sources");
    auto locks = state.at("protected").get<std::set<std::string>>();
    Json conflicts = Json::array(), diff = Json::array();
    for (const auto& [key, patch] : changes.items()) {
        require(patch.is_object() || patch.is_null(), "Invalid object patch");
        const bool addition = !scene.contains(key);
        if (addition) {
            require(patch.is_object() && patch.value("kind", "") == "box",
                    "Only box primitives can be added");
            scene[key] = {{"kind", "box"}};
            sources[key] = estimates();
        }
        if (patch.is_null()) {
            require(!request.at("required").contains(key), "The task references this object");
            const auto removed =
                std::erase_if(locks, [&](const auto& path) { return path.starts_with(key + "."); });
            if (!human && removed) conflicts.push_back(key);
            diff.push_back(Json::array({key, scene.at(key), nullptr}));
            scene.erase(key);
            sources.erase(key);
            continue;
        }
        auto& item = scene.at(key);
        for (const auto& [field, value] : patch.items()) {
            if (addition && field == "kind") continue;
            require(one_of(field, {"name", "position", "rotation", "size", "color", "mass", "inertia",
                                   "friction", "roughness", "fixed"}),
                    field);
            if (item.contains(field) && item.at(field) == value) continue;
            const auto path = key + "." + field;
            if (human)
                locks.insert(path);
            else if (locks.contains(path))
                conflicts.push_back(path);
            diff.push_back(
                Json::array({path, item.contains(field) ? item.at(field) : Json(nullptr), value}));
            item[field] = value;
            if (one_of(field, {"mass", "friction", "inertia"}))
                sources.at(key)[field] = human ? "manual" : "estimated";
        }
    }
    state.at("protected") = locks;
    if (request.at("commit").get<bool>() && !conflicts.empty()) {
        std::string message = "保留人工修改 · ";
        for (const auto& field : conflicts) {
            if (&field != &conflicts.front()) message += ", ";
            message += field.get<std::string>();
        }
        throw Conflict(message);
    }
    auto check = validate(scene, human && request.at("allow_overlap").get<bool>());
    const bool compile = !diff.empty() && conflicts.empty() && !check.invalid;
    return {{"base", state.at("revision")},      {"state", std::move(state)},
            {"conflicts", std::move(conflicts)}, {"diff", std::move(diff)},
            {"errors", std::move(check.errors)}, {"compile", compile}};
}

Json configure(const Json& request) {
    const auto& state = request.at("state");
    check_revision(request, state, "Project changed. Reopen the evaluation rules.");
    const auto& actor = request.at("actor");
    const auto& sim = request.at("simulation");
    const auto& rules = request.at("protocol");
    const auto& reward = request.at("reward");
    if (actor != "human" && (actor != "researcher" || !sim.empty() || !rules.empty()))
        throw Denied("Only a person can confirm a new evaluation protocol");
    Json edit = Json::object();
    if (!rules.empty()) {
        auto next = protocol(state.at("protocol"), rules);
        next["version"] = next.at("version").get<std::uint64_t>() + 1;
        edit["protocol"] = std::move(next);
    }
    if (!reward.is_null()) edit["reward"] = reward;
    if (!sim.empty()) edit["simulation"] = simulation(state.at("simulation"), sim);
    return edit;
}

// A navigation edit is itself an immutable revision. Replay its intent when
// reconstructing the cursor. Non-scene revisions do not invalidate redo.
Json navigate(const Json& request) {
    auto action = request.at("action").get<std::string>();
    require(one_of(action, {"undo", "redo"}), "Unknown history action");
    std::vector<std::int64_t> past, future;
    for (const auto& row : request.at("history")) {
        const auto& change = row.at("changes");
        const auto nav = change.value("navigation", "");
        if (nav == "undo" && past.size() > 1) {
            future.push_back(past.back());
            past.pop_back();
        } else if (nav == "redo" && !future.empty()) {
            past.push_back(future.back());
            future.pop_back();
        } else if (change.contains("generator") || change.contains("patch") ||
                   change.contains("robot") || change.contains("restore_scene")) {
            past.push_back(row.at("id").get<std::int64_t>());
            future.clear();
        }
    }
    if (action == "undo" && past.size() > 1) return past[past.size() - 2];
    if (action == "redo" && !future.empty()) return future.back();
    return nullptr;
}

Json restore(const Json& request) {
    auto state = request.at("state");
    const auto& old = request.at("old");
    bool changed = !request.at("action").is_null();
    for (auto key : {"scene", "protected", "sources", "robot"}) {
        changed |= state.at(key) != old.at(key);
        state.at(key) = old.at(key);
    }
    return changed ? state : Json(nullptr);
}

Json annotate(const Json& request) {
    if (request.at("kind") != "demo") throw Denied("Only demonstrations may be labelled for learning");
    auto labels = request.at("labels");
    const auto& outcome = request.at("outcome");
    const auto& segments = request.at("segments");
    if (!outcome.is_null()) {
        require(outcome.is_string() &&
                    one_of(outcome.get_ref<const std::string&>(), {"success", "failure", "unknown"}),
                "Invalid label");
        labels["outcome"] = outcome;
    }
    if (!request.at("selected").is_null()) labels["selected"] = request.at("selected").get<bool>();
    if (!segments.is_null()) {
        constexpr auto error = "Invalid segment range";
        require(segments.is_array() && request.at("duration").is_number(), error);
        const auto end = request.at("duration").get<double>() + 1e-7;
        for (const auto& segment : segments) {
            require(segment.contains("start") && segment.contains("end") &&
                        bounded(segment.at("start"), 0, end) && bounded(segment.at("end"), 0, end) &&
                        segment.at("start") < segment.at("end") &&
                        segment.value("label", "").find_first_not_of(" \t\r\n\f\v") != std::string::npos,
                    error);
        }
        labels["segments"] = segments;
    }
    if (!request.at("note").is_null()) labels["note"] = request.at("note");
    return labels;
}

Json execute(const Json& request) {
    const auto& op = request.at("op");
    if (op == "job") return virtlab::schedule(request);
    if (op == "create") return create(request);
    if (op == "simulation") return simulation(request.at("defaults"), request.at("values"));
    if (op == "validate") return validate(request.at("scene")).errors;
    if (op == "repair") return repair(request.at("scene"));
    if (op == "plan") return plan(request);
    if (op == "protocol") return protocol(request.at("current"), request.at("patch"));
    if (op == "configure") return configure(request);
    if (op == "navigate") return navigate(request);
    if (op == "restore") return restore(request);
    if (op == "annotate") return annotate(request);
    throw std::invalid_argument("Unknown project command");
}

int reply(std::string_view data, int status, char** response, std::size_t* size) noexcept {
    auto* out = new (std::nothrow) char[data.size() + 1];
    if (!out) return -1;
    std::memcpy(out, data.data(), data.size());
    out[data.size()] = '\0';
    *response = out;
    *size = data.size();
    return status;
}
}  // namespace

VL_API int vl_project_command(const char* request, std::size_t length, char** response,
                              std::size_t* size) noexcept {
    if (!response || !size) return -1;
    *response = nullptr;
    *size = 0;
    if (!request || !length) return 1;
    try {
        auto check_depth = [](int depth, Json::parse_event_t, Json&) {
            require(depth <= 128, "Project data nested too deeply");
            return true;
        };
        const auto data = Json::parse(request, request + length, check_depth);
        return reply(execute(data).dump(), 0, response, size);
    } catch (const Denied& e) {
        return reply(e.what(), 2, response, size);
    } catch (const Conflict& e) {
        return reply(e.what(), 3, response, size);
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (const std::exception& e) {
        return reply(e.what(), 1, response, size);
    } catch (...) {
        return -1;
    }
}

VL_API void vl_project_free(char* response) noexcept { delete[] response; }
