/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_CUDA_IMPL_JACOBI_RIGHT_MULTIPLY_IMPL_CUH_
#define MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_CUDA_IMPL_JACOBI_RIGHT_MULTIPLY_IMPL_CUH_

#include "runtime/device/gpu/cuda_common.h"

template <typename T>
void JacobiRightMultiplyOp(const T *dp, const T *dj, const int *d_indices, T *d_residual, int num_residual,
                           int num_dim_j, int num_dim_p, int indices_dim);

#endif  // MINDSPORE_MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_CUDA_IMPL_JACOBI_RIGHT_MULTIPLY_IMPL_CUH_
