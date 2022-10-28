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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_DENSE_SET_OPERATION_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_DENSE_SET_OPERATION_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
template <typename T>
CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation(const T *x_1_ptr, const T *x_2_ptr, T *input1work_d, T *input2work_d, size_t x_1_size_, size_t x_2_size_, int64_t *y_indices_ptr, T *y_values_ptr,
                                    int64_t *y_shape_ptr, size_t groupshape, T * intermediate_res,
                                    size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
                                    size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id,
                                    cudaStream_t cuda_stream);
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_DENSE_TO_DENSE_SET_OPERATION_IMPL_CUH_
