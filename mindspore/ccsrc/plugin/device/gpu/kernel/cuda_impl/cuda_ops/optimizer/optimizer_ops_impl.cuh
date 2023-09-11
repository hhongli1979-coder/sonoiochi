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
 * WITHOut_t WARRANTIES OR CONDITIONS OF ANY KInp_tD, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_IMPL_CUH_
#include <algorithm>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_vectorized_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/optimizer/optimizer_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/optimizer/optimizer_pub_func.cuh"

template <enum OptimizerOpType Op, typename T, typename S, typename G>
cudaError_t OptimizerOpsCudaFunc(const size_t num, const OptimizerInfo<T, S, G> &info, cudaStream_t stream) {
  TernaryInBinaryOutFunc<Op, T, S, G> func{info.scalars};
  switch (info.inputs.size()) {
    case 2:
      return cuda::elementwise::TernaryInBinaryOut(func, static_cast<uint>(num), info.inputs[0], info.inputs[1],
                                                   info.inputs[0], info.inputs[1], info.gradient, stream);
    default:
      return cudaPeekAtLastError();
  }
}

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_IMPL_CUH_
