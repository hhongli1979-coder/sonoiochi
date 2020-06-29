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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARTITHMETIC_PARAMETER_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARTITHMETIC_PARAMETER_H_

#include "kernel/cpu/arm/lite_kernel.h"


// For Add, Sub, Mul ops.
struct ArithmeticParameter {
    mindspore::kernel::OpParameter op_parameter;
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




#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ARTITHMETIC_PARAMETER_H_
