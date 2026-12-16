// Deliberately has no Python, SQLite, Qt or MuJoCo runtime dependency.
#include <cstdlib>
#include <iostream>
#include <string>

#include "project.h"

namespace {
std::string execute(const std::string& input, int expected = 0) {
    char* data = nullptr;
    std::size_t length = 0;
    const int code = vl_project_command(input.data(), input.size(), &data, &length);
    if (code != expected || !data) {
        std::cerr << "Unexpected status " << code << " for " << input << '\n';
        std::exit(1);
    }
    const std::string result(data, length);
    vl_project_free(data);
    return result;
}
}  // namespace

int main() {
    execute("{}", 1);
    execute("{broken", 1);
    execute(std::string(180, '[') + std::string(180, ']'), 1);
    execute(R"({"op":"plan","actor":"researcher"})", 2);
    execute(R"({"op":"plan","actor":"human","state":{"revision":4},"base":3})", 3);
    execute(R"({"op":"annotate","kind":"evaluation","selected":true})", 2);
    execute(
        R"({"op":"simulation","defaults":{"frequency":500,"timestep":0.003,"gravity":-9},"values":{}})",
        1);
    execute(
        R"({"op":"protocol","current":{"timeout":10,"stable_time":0.5},"patch":{"observations":["cube"]}})",
        1);
    if (execute(R"({"op":"navigate","action":"redo","history":[
        {"id":1,"changes":{"generator":"initial"}},{"id":2,"changes":{"patch":{}}},
        {"id":3,"changes":{"navigation":"undo"}},{"id":4,"changes":{"reward":{}}}]})") != "2")
        return 1;
    if (execute(R"({"op":"repair","scene":{"part":{"size":[1,2,3],"friction":0,"mass":null}}})")
            .find(R"("mass":6000.0)") == std::string::npos)
        return 1;
    vl_project_free(nullptr);
    return 0;
}
