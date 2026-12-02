#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    LTX_CONVROT_INVALID = -1,
    LTX_CONVROT_PACKED = 0,
    LTX_CONVROT_W8A8,
    LTX_CONVROT_RAW
} ltx_convrot_mode;

static inline ltx_convrot_mode ltx_convrot_mode_requested(
        int supported, char *error, size_t error_size) {
    const char *value = getenv("TURBOCIDER_LTX_CONVROT_W8A8");
    const char *raw = getenv("TURBOCIDER_LTX_RAW_CONVROT");
    const char *message = NULL;
    const int raw_enabled = raw && strcmp(raw, "1") == 0;
    const int explicit_w8a8 = value && strcmp(value, "1") == 0;
    if (value && strcmp(value, "0") && strcmp(value, "1"))
        message = "TURBOCIDER_LTX_CONVROT_W8A8 requires 0 or 1";
    else if (raw && strcmp(raw, "0") && strcmp(raw, "1"))
        message = "TURBOCIDER_LTX_RAW_CONVROT requires 0 or 1";
    else if (raw_enabled && explicit_w8a8)
        message = "LTX raw ConvRot and explicit W8A8 are incompatible";
    else if (explicit_w8a8 && !supported)
        message = "LTX W8A8 requires M5+ and macOS 26.4+";
    if (message) {
        if (error && error_size) snprintf(error, error_size, "%s", message);
        return LTX_CONVROT_INVALID;
    }
    if (raw_enabled) return LTX_CONVROT_RAW;
    return (value ? explicit_w8a8 : supported) ? LTX_CONVROT_W8A8 : LTX_CONVROT_PACKED;
}

/* The C/Metal path uses floating activations for its non-W8A8 modes. */
static inline int ltx_convrot_w8a8_requested(int supported,
                                           char *error, size_t error_size) {
    const ltx_convrot_mode mode = ltx_convrot_mode_requested(supported, error, error_size);
    return mode == LTX_CONVROT_INVALID ? -1 : mode == LTX_CONVROT_W8A8;
}
