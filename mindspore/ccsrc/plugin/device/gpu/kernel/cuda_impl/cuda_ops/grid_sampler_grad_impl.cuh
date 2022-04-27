/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_GRID_SAMPLER_GRAD_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_GRID_SAMPLER_GRAD_IMPL_CUH_
#include <algorithm>
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

enum GridSamplerInterpolationMode { BILINEAR = 0, NEAREST, BICUBIC };

enum GridSamplerPaddingMode { ZEROS = 0, BORDER, REFLECTION };

template <typename T>
CUDA_LIB_EXPORT void GridSampler2DGrad(const size_t size, T *grad_addr, T *x_addr,
                                       T *grid_addr, T *dx_addr, T *dgrid_addr,
                                       const std::vector<size_t> &grad_shape, const std::vector<size_t> &x_shape,
                                       const std::vector<size_t> &grid_shape, const std::vector<size_t> &dx_shape,
                                       const std::vector<size_t> &dgrid_shape, const std::vector<size_t> &grad_stride,
                                       const std::vector<size_t> &x_stride, const std::vector<size_t> &grid_stride,
                                       const std::vector<size_t> &dx_stride, const std::vector<size_t> &dgrid_stride,
                                       int8_t interpolation_mode, int8_t padding_mode, bool align_corners,
                                       cudaStream_t cuda_stream);


template <typename T>
CUDA_LIB_EXPORT void GridSampler3DGrad(const size_t size, T *grad_addr, T *x_addr,
                                       T *grid_addr, T *dx_addr, T *dgrid_addr,
                                       const std::vector<size_t> &grad_shape, const std::vector<size_t> &x_shape,
                                       const std::vector<size_t> &grid_shape, const std::vector<size_t> &dx_shape,
                                       const std::vector<size_t> &dgrid_shape, const std::vector<size_t> &grad_stride,
                                       const std::vector<size_t> &x_stride, const std::vector<size_t> &grid_stride,
                                       const std::vector<size_t> &dx_stride, const std::vector<size_t> &dgrid_stride,
                                       int8_t interpolation_mode, int8_t padding_mode, bool align_corners,
                                       cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_GRID_SAMPLER_GRAD_IMPL_CUH_
