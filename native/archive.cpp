// The caller verifies file bytes and record digests. This index checks
// references between those records without copying frames or trainer state.
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "document.h"

namespace virtlab {
namespace {
enum class Visit { Unseen, Visiting, Complete };

struct Entry {
    const Json& row;
    Visit state = Visit::Unseen;
};

using Index = std::unordered_map<std::string, Entry>;

void check_parents(Index& index) {
    // Every recording has at most one parent. Resolve shared prefixes once
    // and keep deep chains off the host's call stack.
    std::vector<Entry*> path;
    for (auto& [id, start] : index) {
        Entry* current = &start;
        while (current->state != Visit::Complete) {
            require(current->state != Visit::Visiting, "Cyclic recording lineage: " + id);
            current->state = Visit::Visiting;
            path.push_back(current);
            const auto& row = current->row;
            if (row.at("parent").is_null() || row.at("parent") == "") break;
            const auto& parent = row.at("parent").get_ref<const std::string&>();
            const auto next = index.find(parent);
            require(next != index.end() && row.at("parent_sha256") == next->second.row.at("digest"),
                    "Missing or mismatched parent run: " + parent);
            current = &next->second;
        }
        for (auto* entry : path) entry->state = Visit::Complete;
        path.clear();
    }
}
}  // namespace

Json archive_index(const Json& request) {
    const auto& runs = request.at("runs");
    const auto& jobs = request.at("jobs");
    require(runs.is_array() && jobs.is_array(), "Expected runs and jobs");
    Index index;
    index.reserve(runs.size());
    for (const auto& row : runs) {
        const auto& id = row.at("id").get_ref<const std::string&>();
        require(row.at("digest").is_string() && index.emplace(id, Entry{row}).second,
                "Invalid or duplicate recording: " + id);
    }
    check_parents(index);
    std::unordered_set<std::string> tasks;
    for (const auto& task : jobs) {
        const auto& id = task.at("id").get_ref<const std::string&>();
        require(tasks.insert(id).second, "Duplicate job: " + id);
        require(one_of(task.at("status").get_ref<const std::string&>(),
                       {"completed", "paused", "interrupted", "stopped", "failed"}),
                "Invalid job state in bundle");
        require(task.at("demos").is_array(), "Expected training demonstrations");
        for (const auto& source : task.at("demos")) {
            const auto& demo = source.at("id").get_ref<const std::string&>();
            const auto item = index.find(demo);
            require(item != index.end() && item->second.row.at("kind") == "demo" &&
                        source.at("digest") == item->second.row.at("digest"),
                    "Missing or mismatched training demonstration: " + demo);
        }
    }

    // Only the selected ID travels in a bundle. Reconstruct a valid entry
    // point after validation, without importing another user's desktop state.
    if (!request.at("focus").is_string()) return nullptr;
    const auto& key = request.at("focus").get_ref<const std::string&>();
    if (tasks.contains(key)) return {{"mode", "training"}, {"job", key}};
    const auto item = index.find(key);
    if (item == index.end()) return nullptr;
    const auto& row = item->second.row;
    if (row.at("kind") == "demo") return {{"mode", "datasets"}, {"demo", key}};
    if (row.at("kind") == "branch" && row.at("parent").is_string() && row.at("parent") != "")
        return {{"mode", "experiments"}, {"original", row.at("parent")}, {"branch", key}};
    return {{"mode", "debug"}, {"debug", key}, {"debug_time", 0.0}};
}
}  // namespace virtlab
