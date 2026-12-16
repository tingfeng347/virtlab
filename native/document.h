#pragma once
#include <algorithm>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <stdexcept>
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

Json schedule(const Json& event);
}  // namespace virtlab
