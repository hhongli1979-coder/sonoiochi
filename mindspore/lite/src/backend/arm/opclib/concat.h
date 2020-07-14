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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONCAT_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONCAT_H_

#include "src/backend/arm/opclib/op_base.h"
struct ConcatParameter {
  OpParameter op_parameter_;
  int axis_;
};

void Concat(float **input, int input_num, int axis, int **inputs_output_shape, size_t shape_size, float *output);

void Concat(int8_t **inputs, int8_t *output_ptr, QuantConcatParam *quant_concat_parm, int axis);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONCAT_H_
