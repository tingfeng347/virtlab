#pragma once
#include <algorithm>
#include <array>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace virtlab {
using Json = nlohmann::ordered_json;

struct Denied : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Conflict : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void require(bool valid, const std::string& message) {
    if (!valid) throw std::invalid_argument(message);
}

inline bool one_of(std::string_view key, std::initializer_list<std::string_view> allowed) {
    return std::find(allowed.begin(), allowed.end(), key) != allowed.end();
}

// The model loader also accepts direct physics scenes without editor metadata.
// Share the structural checks while leaving editing limits to the project.
inline std::array<double, 3> coordinates(const Json& item, const std::string& field) {
    require(item.contains(field), field);
    const auto& v = item.at(field);
    require(v.is_array() && v.size() == 3, field);
    std::array<double, 3> result{};
    for (int i = 0; i < 3; ++i) {
        require(v.at(i).is_number(), field);
        result[i] = v.at(i).get<double>();
    }
    return result;
}

Json archive_index(const Json& request);
Json schedule(const Json& event);
Json scene_model(const Json& scene, double wall, double floor);
}  // namespace virtlab
