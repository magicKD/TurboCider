#pragma once
#import <Metal/Metal.h>

static inline int tc_metal_int8_tensorops_available(id<MTLDevice> device) {
    if (@available(macOS 26.4, *)) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        return [device supportsFamily:MTLGPUFamilyApple10];
#else
        // Apple10's published value also works with pre-26 SDK headers.
        return [device supportsFamily:(MTLGPUFamily)1010];
#endif
    }
    return 0;
}
