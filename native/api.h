#pragma once

// One shared library per installation. Expose only C entry points, never
// STL types or C++ exceptions across the host/runtime boundary.
#if defined(_WIN32) && defined(VIRTLAB_BUILD_RUNTIME)
#define VL_API extern "C" __declspec(dllexport)
#elif defined(_WIN32) && !defined(VIRTLAB_STATIC)
#define VL_API extern "C" __declspec(dllimport)
#elif defined(_WIN32)
#define VL_API extern "C"
#else
#define VL_API extern "C" __attribute__((visibility("default")))
#endif

inline constexpr int VL_PLATFORM_ABI = 1;
VL_API int vl_platform_abi() noexcept;
