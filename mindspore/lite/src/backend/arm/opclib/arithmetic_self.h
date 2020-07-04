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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_SELF_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_SELF_H

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/op_base.h"

// For Abs, Cos, Exp, Log, Square, Sqrt, Rsqrt ops.
struct ArithmeticSelfParameter {
  OpParameter op_parameter;
};

void ElementAbs(float *input, float *output, int element_size);

void ElementCos(float *input, float *output, int element_size);

void ElementExp(float *input, float *output, int element_size);

void ElementLog(float *input, float *output, int element_size);

void ElementSquare(float *input, float *output, int element_size);

void ElementSqrt(float *input, float *output, int element_size);

void ElementRsqrt(float *input, float *output, int element_size);

void ElementSin(float *input, float *output, int element_size);

void ElementLogicalNot(float *input, float *output, int element_size);


#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARITHMETIC_SELF_H
