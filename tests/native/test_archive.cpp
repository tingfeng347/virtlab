#include <cassert>
#include <string>

#include "document.h"

using virtlab::archive_index;
using virtlab::Json;

int main() {
    Json request = {{"runs", Json::array()}, {"jobs", Json::array()}, {"focus", nullptr}};
    auto& rows = request.at("runs");
    auto& jobs = request.at("jobs");
    rows.push_back({{"id", "EP_001"}, {"kind", "demo"}, {"parent", nullptr}, {"digest", "demo"}});
    jobs.push_back({{"id", "BC_001"},
                    {"status", "paused"},
                    {"demos", Json::array({{{"id", "EP_001"}, {"digest", "demo"}}})}});
    // A long chain, with the parents appearing after their children.
    for (int i = 10000; i >= 1; --i) {
        rows.push_back({{"id", "BR_" + std::to_string(i)},
                        {"kind", "branch"},
                        {"parent", i == 1 ? "EP_001" : "BR_" + std::to_string(i - 1)},
                        {"digest", std::to_string(i)},
                        {"parent_sha256", i == 1 ? "demo" : std::to_string(i - 1)}});
    }
    assert(archive_index(request).is_null());
    request["focus"] = "BR_10000";
    assert(archive_index(request).at("original") == "BR_9999");
    request["focus"] = "BC_001";
    assert(archive_index(request).at("mode") == "training");

    auto rejected = [&](const char* detail) {
        try {
            archive_index(request);
            assert(false);
        } catch (const std::invalid_argument& error) {
            assert(std::string(error.what()).find(detail) != std::string::npos);
        }
    };
    jobs[0]["status"] = "running";
    rejected("job state");
    jobs[0]["status"] = "paused";
    rows[0]["kind"] = "evaluation";
    rejected("training demonstration");
    rows[0]["kind"] = "demo";
    rows[0]["parent"] = "BR_10000";
    rows[0]["parent_sha256"] = "10000";
    rejected("Cyclic");
    rows[0]["parent"] = "BR_9999";
    rejected("mismatched parent");
}
