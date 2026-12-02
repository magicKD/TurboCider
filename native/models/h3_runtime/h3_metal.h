#ifndef H3_METAL_H
#define H3_METAL_H

#include "h3.h"

#ifdef __cplusplus
extern "C" {
#endif

int h3_metal_probe(h3_device_info *info, char *error, size_t error_size);
int h3_metal_int8_tensorops_available(void);

#ifdef __cplusplus
}
#endif

#endif
