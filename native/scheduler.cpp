// The database adapter reads the current row inside a transaction. A command
// produces just the columns to change. An empty result is an idempotent no-op.
#include <cstdint>

#include "document.h"

namespace virtlab {
namespace {
bool active(std::string_view status) {
    return one_of(status, {"queued", "running", "pausing", "stopping"});
}

Json prepare(const Json& event) {
    const auto& actor = event.at("actor");
    const auto& algorithm = event.at("algorithm");
    require(algorithm == "ppo" || algorithm == "bc", "Algorithm must be 'bc' or 'ppo'");
    if (actor != "human" && actor != "researcher") throw Denied(actor.get<std::string>());
    auto count = event.at("iterations");
    if (count.is_null()) count = algorithm == "bc" ? 6 : 8;
    require(count.is_number_integer() && count > 0 && count <= 100000,
            "Expected an integer iteration count in [1, 100000]");
    const auto& seed = event.at("seed");
    require(seed.is_string() && !seed.empty() &&
                seed.get_ref<const std::string&>().find_first_not_of("0123456789") == std::string::npos,
            "Expected a non-negative integer seed");
    auto budget = event.at("budget");
    if (budget.is_null()) budget = Json::object();
    constexpr auto error = "Expected a positive seconds or bytes budget";
    require(budget.is_object(), error);
    for (const auto& [resource, limit] : budget.items()) {
        require(((resource == "bytes" && limit.is_number_unsigned()) ||
                 (resource == "seconds" && limit.is_number())) &&
                    limit > 0,
                error);
    }
    return {{"iterations", count}, {"budget", budget}};
}

Json admission(const Json& event) {
    const auto& revision = event.at("revision");
    const auto& expected = event.at("expected_revision");
    if (revision != event.at("snapshot") || (!expected.is_null() && expected != revision) ||
        !event.at("demos_match").get<bool>()) {
        throw Conflict("场景或示范已变更，请重新核对训练设置。");
    }
    if (event.at("algorithm") == "bc" && event.at("demos") == 0)
        throw std::invalid_argument("请先在数据集中选择示范轨迹");
    return {{"status", "queued"}, {"request", "run"}};
}

Json control(const Json& event) {
    const auto& status = event.at("status").get_ref<const std::string&>();
    const auto& action = event.at("action");
    if (action == "resume") {
        require(one_of(status, {"paused", "interrupted", "failed", "stopped"}),
                "Cannot resume " + status);
        return {{"status", "queued"}, {"request", "run"}, {"error", nullptr}, {"pid", nullptr}};
    }
    require(action == "pause" || action == "stop", "Invalid job control");
    if (status == "paused" && action == "stop") return {{"status", "stopped"}, {"request", "stop"}};
    // A late pause cannot downgrade an existing stop or reopen a finished run.
    if (!active(status) || status == "stopping" || (status == "pausing" && action == "pause"))
        return Json::object();
    return {{"status", action == "pause" ? "pausing" : "stopping"}, {"request", action}};
}

Json claim(const Json& event) {
    const auto& status = event.at("status");
    const auto& owner = event.at("pid");
    const auto& worker = event.at("worker");
    if ((status != "queued" && status != "pausing" && status != "stopping") ||
        (!owner.is_null() && owner != worker))
        return Json::object();
    return {{"status", status == "queued" ? Json("running") : status}, {"pid", worker}};
}

Json lost(const Json& event) {
    const auto& status = event.at("status").get_ref<const std::string&>();
    const auto& pid = event.at("pid");
    if (!active(status) || pid != event.at("observed_pid")) return Json::object();
    return {{"status", status == "queued" && !pid.is_null() ? "failed" : "interrupted"},
            {"pid", nullptr}};
}

Json checkpoint(const Json& event) {
    const auto& budget = event.at("budget");
    const bool over = (budget.contains("seconds") && event.at("seconds") >= budget.at("seconds")) ||
                      (budget.contains("bytes") && event.at("bytes") >= budget.at("bytes"));
    const bool running = event.at("request") == "run";
    if (running && over && event.at("iteration") < event.at("iterations")) {
        return {{"continue", false},
                {"update", {{"request", "pause"}, {"error", "Experiment budget reached"}}}};
    }
    return {{"continue", running}, {"update", Json::object()}};
}

Json finish(const Json& event) {
    const auto& request = event.at("request");
    const bool complete = event.at("iteration") >= event.at("iterations");
    const char* status = complete             ? "completed"
                         : request == "pause" ? "paused"
                         : request == "stop"  ? "stopped"
                                              : "interrupted";
    return {{"status", status}, {"pid", nullptr}};
}

Json balance(const Json& event) {
    constexpr auto unknown = "Cannot verify previous training usage against the session budget";
    constexpr auto exhausted = "Experiment budget reached";
    const auto& history = event.at("usage");
    for (const auto& task : history) {
        if (active(task.at("status").get_ref<const std::string&>()))
            throw Denied("A research job is active. Wait for it to finish or pause.");
    }
    if (history.size() != event.at("count") || event.at("lost").get<bool>()) throw Denied(unknown);
    if (!event.at("bytes").is_number_unsigned() || !event.at("seconds").is_number())
        throw Denied(exhausted);
    double seconds = event.at("seconds").get<double>();
    auto bytes = event.at("bytes").get<std::uint64_t>();
    for (const auto& task : history) {
        const auto& used = task.at("seconds");
        const auto& size = task.at("bytes");
        if (!one_of(task.at("status").get_ref<const std::string&>(),
                    {"completed", "paused", "stopped"}) ||
            task.at("actor") != "researcher" || !used.is_number() || used <= 0 ||
            !size.is_number_unsigned() || size == 0)
            throw Denied(unknown);
        seconds -= used.get<double>();
        const auto amount = size.get<std::uint64_t>();
        bytes = amount >= bytes ? 0 : bytes - amount;
    }
    if (seconds <= 0 || bytes == 0) throw Denied(exhausted);
    return {{"seconds", seconds}, {"bytes", bytes}};
}
}  // namespace

Json schedule(const Json& event) {
    const auto& name = event.at("event");
    if (name == "prepare") return prepare(event);
    if (name == "admit") return admission(event);
    if (name == "control") return control(event);
    if (name == "claim") return claim(event);
    if (name == "lost") return lost(event);
    if (name == "checkpoint") return checkpoint(event);
    if (name == "finish") return finish(event);
    if (name == "balance") return balance(event);
    throw std::invalid_argument("Unknown job event");
}
}  // namespace virtlab
