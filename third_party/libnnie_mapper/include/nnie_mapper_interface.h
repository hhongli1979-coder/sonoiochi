/*
 * Copyright (c) Hisilicon Technologies Co., Ltd. 2019-2020. All rights reserved.
 * Description: Head file of nnie mapper compile interface!
 * Author: SVP Team
 * Create: 2019-11-29
 */

#ifndef NNIE_MAPPER_INTERFACE_H
#define NNIE_MAPPER_INTERFACE_H

#include <stdint.h>

#ifdef _WIN32
#define FUNC_EXPORT_DECL __declspec(dllexport)
#else
#define FUNC_EXPORT_DECL __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* *
 * @brief: A nnie mapper compile interface without prototxt and caffemodel file
 * @param: [in] Cfg file path
 * @param: [in] Serialized array of prototxt
 * @param: [in] Byte length of serialized array of prototxt
 * @param: [in] Serialized array of caffemodel
 * @param: [in] Byte length of serialized array of caffemodel
 * @return: true: compile success; false compile failed
 */

FUNC_EXPORT_DECL bool GenerateModelBinary(const char *cfgFile, const char *protoArray, const int32_t protoArraySize,
                                          const char *paramArray, const int32_t paramArraySize);

#ifdef __cplusplus
}
#endif

#endif
