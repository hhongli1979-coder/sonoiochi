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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPT_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPT_IMPL_CUH_
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/binary_func.cuh"
enum class BroadcastType { element_wise = 0, left_scalar = 1, right_scalar = 2, broadcast = 3 };
template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
cudaError_t BinaryOpWithBroadcastCudaFunc(const BroadcastType broadcast_type, const size_t out_num,
                                          const std::vector<int64_t> &inp0_shape,
                                          const std::vector<int64_t> &inp1_shape, const std::vector<int64_t> &out_shape,
                                          IN0 *input0, IN1 *input1, OUT *output, size_t device_id,
                                          cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_OPT_IMPL_CUH_
