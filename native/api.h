#pragma once

// One shared library per installation. Expose only C entry points, never
// STL types or C++ exceptions across the host/runtime boundary.
#ifdef _WIN32
#define VL_API extern "C" __declspec(dllexport)
#else
#define VL_API extern "C" __attribute__((visibility("default")))
#endif
