#pragma once
#include <cstddef>

#include "api.h"

// Stateless commands against an immutable project revision. UTF-8 JSON is used
// for infrequent document edits only, never for per-step physics or pixels.
// Return 0 for a JSON value, 1 for invalid input, 2 for a permission error,
// 3 for a revision/ownership conflict, -1 for allocation/runtime failure.
// The caller owns the returned bytes and releases them via vl_project_free.
VL_API int vl_project_command(const char* request, std::size_t length, char** response,
                              std::size_t* size) noexcept;
VL_API void vl_project_free(char* response) noexcept;
