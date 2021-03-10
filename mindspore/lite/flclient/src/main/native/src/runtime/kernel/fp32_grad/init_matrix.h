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
#ifndef MINDSPORE_LITE_MICRO_RUNTIME_KERNEL_FP32_GRAD_INIT_MATRIX_H_
#define MINDSPORE_LITE_MICRO_RUNTIME_KERNEL_FP32_GRAD_INIT_MATRIX_H_

#include "nnacl/fp32/matmul.h"

#ifdef __cplusplus
extern "C" {
#endif

void InitMatrixA(float *src_ptr, float *dst_ptr, MatMulParameter *params_);

void InitMatrixB(float *src_ptr, float *dst_ptr, MatMulParameter *params_);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_LITE_MICRO_RUNTIME_KERNEL_FP32_GRAD_INIT_MATRIX_H_
