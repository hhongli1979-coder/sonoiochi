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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DEFORMABLE_OFFSETS_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DEFORMABLE_OFFSETS_IMPL_CUH_

#include <cuda_runtime.h>
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"

CUDA_LIB_EXPORT void GenPositionGrid(const int kernel_h, const int kernel_w, const int stride_h, const int stride_w,
                                     const int dilations_h, const int dilations_w, const int pad_l, const int pad_t,
                                     const int output_w, const size_t num, int *position_grid, const uint32_t device_id,
                                     cudaStream_t cuda_stream);

template <typename T>
CUDA_LIB_EXPORT void DeformableOffsetsNHWC(const T *input, const T *offsets, const int *position_grid, int n, int c,
                                           int input_h, int input_w, int dfm_group, int kernel_h, int kernel_w,
                                           int output_h, int output_w, T *output, const uint32_t device_id,
                                           cudaStream_t cuda_stream);

template <typename T>
CUDA_LIB_EXPORT void DeformableOffsetsNCHW(const T *input, const T *offsets, const int *position_grid, int n, int c,
                                           int input_h, int input_w, int dfm_group, int kernel_h, int kernel_w,
                                           int output_h, int output_w, T *output, const uint32_t device_id,
                                           cudaStream_t cuda_stream);
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DEFORMABLE_OFFSETS_IMPL_CUH_
