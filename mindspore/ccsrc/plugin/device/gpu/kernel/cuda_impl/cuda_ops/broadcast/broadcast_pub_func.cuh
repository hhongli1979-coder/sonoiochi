/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_PUB_FUNC_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_PUB_FUNC_CUH_
#include <vector>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_ops_types.cuh"

template <enum BroadcastOpType OP, typename Inp_t, typename Out_t>
CUDA_LIB_EXPORT cudaError_t UnaryOpWithBroadcastCudaFunc(const std::vector<int64_t> &inp_shape,
                                                         const std::vector<int64_t> &out_shape, Inp_t *input,
                                                         Out_t *output, cudaStream_t cuda_stream);

template <enum BroadcastOpType OP, typename In0_t, typename In1_t, typename Out_t>
CUDA_LIB_EXPORT cudaError_t BinaryOpWithBroadcastCudaFunc(const std::vector<int64_t> &in0_shape,
                                                          const std::vector<int64_t> &in1_shape,
                                                          const std::vector<int64_t> &out_shape, In0_t *input0,
                                                          In1_t *input1, Out_t *output, cudaStream_t cuda_stream);

template <enum BroadcastOpType OP, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
CUDA_LIB_EXPORT cudaError_t TernaryOpWithBroadcastCudaFunc(
  const std::vector<int64_t> &in0_shape, const std::vector<int64_t> &in1_shape, const std::vector<int64_t> &in2_shape,
  const std::vector<int64_t> &out_shape, In0_t *input0, In1_t *input1, In2_t *input2, Out_t *output,
  const std::vector<int64_t> &scalars, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BROADCAST_PUB_FUNC_CUH_
