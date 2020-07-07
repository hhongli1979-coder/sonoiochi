/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_COMMON_COMMON_FUNC_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_COMMON_COMMON_FUNC_H_

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "src/backend/arm/opclib/op_comm.h"

#ifdef __cplusplus
extern "C" {
#endif
void MatrixAdd(const float *matDataA, const float *matDataB, float *matDataC, size_t aStride, size_t bStride,
               size_t cStride, size_t width, size_t height);
void IndirectGemmFp32_8x8(float *output, const float *input, const float *weight, const float *bias, size_t step,
                          size_t ic4, size_t output_channel, size_t offset, size_t mode, size_t writeC4, size_t relu, size_t relu6);
#ifdef __cplusplus
}
#endif

#endif /* MINDSPORE_LITE_SRC_BACKEND_ARM_COMMON_COMMON_FUNC_H_ */
