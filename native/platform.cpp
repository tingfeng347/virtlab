#include "api.h"

// Independent of the physics backend's version. Increment when changing
// the contract between the desktop/worker and the native runtime.
VL_API int vl_platform_abi() noexcept { return VL_PLATFORM_ABI; }
