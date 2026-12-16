#include <cassert>

#include "document.h"

using virtlab::Json;
using virtlab::schedule;

int main() {
    const auto decision = [](const char* job, const char* op) {
        return schedule({{"event", "control"}, {"status", job}, {"action", op}});
    };
    for (auto state : {"running", "queued", "pausing"})
        assert(decision(state, "stop").at("status") == "stopping");
    for (auto state : {"stopping", "completed", "interrupted", "failed", "paused", "stopped"})
        assert(decision(state, "pause").empty());
    assert(decision("paused", "stop").at("status") == "stopped");
    assert(decision("interrupted", "resume").at("status") == "queued");

    // A stale observer cannot interrupt a replacement worker.
    Json event = {{"event", "lost"}, {"status", "running"}, {"observed_pid", 2}, {"pid", 3}};
    assert(schedule(event).empty());
    event["pid"] = 2;
    assert(schedule(event).at("status") == "interrupted");
    event["event"] = "claim";
    event["worker"] = 3;
    event["status"] = "queued";
    assert(schedule(event).empty());
    event["pid"] = 3;
    assert(schedule(event).at("status") == "running");

    // A user stop has precedence even if the same step spent the budget.
    event = {{"event", "checkpoint"},      {"iteration", 2}, {"iterations", 3},
             {"budget", {{"seconds", 2}}}, {"seconds", 2.0}, {"request", "stop"}};
    assert(schedule(event).at("update").empty() && !schedule(event).at("continue").get<bool>());
    event["request"] = "run";
    assert(schedule(event).at("update").at("request") == "pause");
    event["iteration"] = 3;
    assert(schedule(event).at("continue").get<bool>());
    event["event"] = "finish";
    event["request"] = "pause";
    assert(schedule(event).at("status") == "completed");
}
