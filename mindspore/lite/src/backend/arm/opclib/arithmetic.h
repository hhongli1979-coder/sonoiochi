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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_H

#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/op_base.h"

// For Add, Sub, Mul ops.
struct ArithmeticParameter {
  OpParameter op_parameter;
  bool broadcasting_;
  size_t ndim_;
  int in_shape0_[5];
  int in_shape1_[5];
  int out_shape_[5];

  int in_strides0_[5];
  int in_strides1_[5];
  int out_strides_[5];

  int multiples0_[5];
  int multiples1_[5];
};

void ElementMul(float *input0, float *input1, float *output, int element_size);
void BroadcastMul(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param);

void ElementAdd(float *input0, float *input1, float *output, int element_size);
void BroadcastAdd(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param);

void ElementSub(float *input0, float *input1, float *output, int element_size);
void BroadcastSub(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param);

void ElementDiv(float *input0, float *input1, float *output, int element_size);
void BroadcastDiv(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param);

void ElementLogicalNot(float *input0, float *input1, float *output, int element_size);
void BroadcastLogicalNot(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param);

void ElementLogicalOr(float *input0, float *input1, float *output, int element_size);
void BroadcastLogicalOr(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                        int element_size, ArithmeticParameter *param);

void ElementMaximum(float *input0, float *input1, float *output, int element_size);
void BroadcastMaximum(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                      int element_size, ArithmeticParameter *param);

void ElementMinimum(float *input0, float *input1, float *output, int element_size);
void BroadcastMinimum(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                      int element_size, ArithmeticParameter *param);
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_H
