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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FUNC_COMM_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FUNC_COMM_H_

#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "csrc/op_common.h"
#include "cinclude/tensor.h"
#include "common_c/common.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

namespace mindspore {
namespace predict_c {
#ifdef __cplusplus
extern "C" {
#endif
#define CAL_STEP 4
#define FP16_OUTPUT_PIX_TILE_SIZE 8
#define FP16_OUTPUT_CHN_TILE_SIZE 8
void MSAddBias(float* dst, const float* bias, size_t planeNumber, size_t biasNumber);
void MSAddBiasRelu(float* dst, const float* bias, size_t planeNumber, size_t biasNumber);
void MSAddBiasRelu6(float* dst, const float* bias, size_t planeNumber, size_t biasNumber);
void MSPackC4Uint8(uint8_t* dst, const uint8_t* src, size_t area, size_t depth);
void MSUnpackC4(float* dst, const float* src, size_t area, size_t depth);
void MSUnpackC4Uint8(uint8_t* dst, const uint8_t* src, size_t area, size_t depth);
void NC4HW4ToNHWC(const float* srcData, float* dstData, size_t area, size_t n, size_t c, int tid, int threadNum);
void NC4HW4ToNHWCUint8(const uint8_t* srcData, uint8_t* dstData, size_t area, size_t n, size_t c, int tid,
                       int threadNum);
void NHWCToNC4HW4(const float* srcData, float* dstData, size_t area, size_t n, size_t c, int tid, int threadNum);
void NHWCToNC4HW4Uint8(const uint8_t* srcData, uint8_t* dstData, size_t area, size_t n, size_t c, int tid,
                       int threadNum);
void MSCopyC4WithStride(const float* source, float* dest, size_t srcStride, size_t dstStride, size_t count);
void MSUInt8ToInt16WithOffsetC4Common(int16_t* dst, const uint8_t* src, size_t zeroPoint, size_t sizeQuad,
                                      size_t dstStride, size_t srcStride);
void MSUInt8ToInt16WithOffsetC4Fast(int16_t* dst, const uint8_t* src, size_t zeroPoint, size_t sizeQuad,
                                    size_t depthQuad, size_t dstZStep, size_t srcZStep);

void MSPackC4(float* dst, const float* src, size_t area, size_t depth);
int NchwToNc4hw4(Tensor* input, Tensor* output);
int Nc4hw4ToNchw(Tensor* input, Tensor* output);
void MSExpC8(float* dest, const float* source, const float* parameters, size_t countC8);
void MSExp(float* dst, const float* src, size_t dataSize);
int axisNhwcToNchw(int nhwc_axis);

// restore weight data from float32 to int8
int RestoreFilter(const OpDef& opDef, Tensor* filter);
int RestoreMulWeight(const OpDef& opDef, Tensor* filter);
#ifdef __cplusplus
}
#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FUNC_COMM_H_
