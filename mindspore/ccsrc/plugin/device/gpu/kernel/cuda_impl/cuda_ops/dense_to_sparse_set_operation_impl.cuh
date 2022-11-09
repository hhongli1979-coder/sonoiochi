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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

template <typename T>
CUDA_LIB_EXPORT void CalSparseStride(int64_t num_elements, T* b_indices_ptr, size_t *group_shape_d,int64_t* running_group_indices_d, size_t set2_nums, size_t dims_number, 
                                    size_t* set2_set_sizes_d, const uint32_t &device_id, cudaStream_t cuda_stream);

template <typename T>
CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation(T *a_ptr, T *b_values_ptr, T* a_work_d,T* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_, size_t set_operation,
                                                size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim, size_t dims_number,
                                                T* intermediate_res_ptr, int64_t* group_indices_d, size_t* shapes,
                                                int64_t* output_indices_ptr, T* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_SPARSE_SET_OPERATION_IMPL_CUH_
