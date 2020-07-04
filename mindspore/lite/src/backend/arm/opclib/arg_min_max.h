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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARG_MIN_MAX_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARG_MIN_MAX_H

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/op_base.h"

// For arg min, arg max.
struct ArgMinMaxParameter {
    OpParameter op_parameter_;
    int axis_;
    int topk_;
    int axis_type_;
    bool out_value_;
    bool keep_dims_;
};

int GetAxis(int dims_size, int axis);
void ArgMax(float *input, float *output, int *shape, int dims_number, int axis, bool out_value);
void ArgMin(float *input, float *output, int *shape, int dims_number, int axis, bool out_value);
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_ARG_MIN_MAX_H
