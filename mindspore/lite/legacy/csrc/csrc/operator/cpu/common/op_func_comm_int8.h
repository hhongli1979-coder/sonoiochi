/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_OP_FUNC_COMM_INT8_H
#define MINDSPORE_OP_FUNC_COMM_INT8_H

#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>
#include "op_common.h"

#if defined(_MSC_VER)
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif

namespace mindspore {
namespace predict_c {
#ifdef __cplusplus
extern "C" {
#endif

void MSConvolutionInt8Run8x8(int16_t* dst_x, const int8_t* src_unit, const int8_t* weight_start, size_t icD8,
                             size_t xCount, size_t yCount, size_t dilateY_step, size_t dilateX_step,
                             size_t weight_sy_step);
void MSScaleBias2FloatC4(float* dst, const int16_t* src, const float* alpha, const float* bias, size_t sizeQuad);
void MSScaleBias2FloatC4Relu(float* dst, const int16_t* src, const float* alpha, const float* bias, size_t sizeQuad);
void MSScaleBias2FloatC4Relu6(float* dst, const int16_t* src, const float* alpha, const float* bias, size_t sizeQuad);

void MSConvRunForUnitDepthWiseInt8(float* dst, const int8_t* src, const int8_t* weight, size_t fw, size_t fh,
                                   size_t weight_y_step, size_t dilateX_step, size_t dilateY_step, const float* scale);
void MSFloat2Int8(const float* src, int8_t* dst, size_t sizeQuad, const float* scalep, ssize_t minValue,
                  ssize_t maxValue);

#ifdef __cplusplus
}
#endif
}  // namespace predict_c
}  // namespace mindspore
#endif  // MINDSPORE_OP_FUNC_COMM_INT8_H
