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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_NNACL_FP16_ARITHMETIC_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_NNACL_FP16_ARITHMETIC_H_

#include "nnacl/op_base.h"
#include "nnacl/arithmetic_common.h"
#include "nnacl/errorcode.h"

#ifdef __cplusplus
extern "C" {
#endif
int ElementMulFp16(float *input0, float *input1, float *output, int element_size);
int ElementMulReluFp16(float *input0, float *input1, float *output, int element_size);
int ElementMulRelu6Fp16(float *input0, float *input1, float *output, int element_size);
int BroadcastMulFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param);

int ElementAddFp16(float *input0, float *input1, float *output, int element_size);
int ElementAddReluFp16(float *input0, float *input1, float *output, int element_size);
int ElementAddRelu6Fp16(float *input0, float *input1, float *output, int element_size);

int BroadcastAddFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param);

int ElementSubFp16(float *input0, float *input1, float *output, int element_size);
int ElementSubReluFp16(float *input0, float *input1, float *output, int element_size);
int ElementSubRelu6Fp16(float *input0, float *input1, float *output, int element_size);
int BroadcastSubFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param);

int ElementDivFp16(float *input0, float *input1, float *output, int element_size);
int ElementDivReluFp16(float *input0, float *input1, float *output, int element_size);
int ElementDivRelu6Fp16(float *input0, float *input1, float *output, int element_size);
int BroadcastDivFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param);

int ElementLogicalAndFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastLogicalAndFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                            int element_size, ArithmeticParameter *param);

int ElementLogicalOrFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastLogicalOrFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                           int element_size, ArithmeticParameter *param);

int ElementMaximumFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastMaximumFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param);

int ElementMinimumFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastMinimumFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param);

int ElementFloorDivFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastFloorDivFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param);

int ElementFloorModFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastFloorModFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param);

int ElementSquaredDifferenceFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastSquaredDifferenceFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                                   int element_size, ArithmeticParameter *param);

int ElementNotEqualFp16(float *input0, float *input1, float *output, int element_size);

int BroadcastNotEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param);

int ElementEqualFp16(float *input0, float *input1, float *output, int element_size);

int BroadcastEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                       int element_size, ArithmeticParameter *param);

int ElementLessFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastLessFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                      int element_size, ArithmeticParameter *param);

int ElementLessEqualFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastLessEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                           int element_size, ArithmeticParameter *param);

int ElementGreaterFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastGreaterFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param);

int ElementGreaterEqualFp16(float *input0, float *input1, float *output, int element_size);
int BroadcastGreaterEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                              int element_size, ArithmeticParameter *param);
#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_NNACL_ARITHMETIC_H_
