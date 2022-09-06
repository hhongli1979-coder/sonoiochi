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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_RAGGED_TENSOR_TO_SPARSE_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_RAGGED_TENSOR_TO_SPARSE_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include <curand_kernel.h>
template <typename T, typename S>
CUDA_LIB_EXPORT void RaggedTensorToSparse( T** rt_nested_splits, const S *rt_dense_values,
                                           int64_t *sparse_indices, S *sparse_values, int64_t *sparse_dense_shape,
                                           const size_t rank, size_t *indices_index, size_t *indices_temp, T *row_count,
                                           size_t* static_count, T *shape_temp, size_t *len_each_row, 
                                           const size_t value_num, const size_t value_dim, const size_t* value_shape, size_t* error_flag, size_t* flag,
                                           const uint32_t &device_id, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_RAGGED_TENSOR_TO_SPARSE_IMPL_CUH_