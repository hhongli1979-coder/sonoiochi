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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_COMMON_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_COMMON_CUH_

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/optimizer/optimizer_pub_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_vectorized_impl.cuh"

#define DEVICE __device__ __forceinline__
#define DEVICE_HOST __device__ __host__ __forceinline__

template <enum OptimizerOpType Op, typename T, typename S, typename G>
struct TernaryInBinaryOutFunc {
  __device__ __host__ __forceinline__ TernaryInBinaryOutFunc() {}
  __device__ __host__ __forceinline__ TernaryInBinaryOutFunc(const std::vector<S *> &scalars) {}
  __device__ __forceinline__ void operator()(T *val0, T *val1, const G *gradient) const { return; }
};

#define REGISTER_OPTIMIZER_OP_CUDA_FUNC_TYPE(Op, T, S, G)                 \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, T, S, G>( \
    const size_t num, const OptimizerInfo<T, S, G> &info, cudaStream_t cuda_stream);

#define REGISTER_OPTIMIZER_OP_CUDA_FUNC_FLOAT_TYPE(Op)                                           \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, half, half, half>(               \
    const size_t num, const OptimizerInfo<half, half, half> &info, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, float, float, float>(            \
    const size_t num, const OptimizerInfo<float, float, float> &info, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, double, double, double>(         \
    const size_t num, const OptimizerInfo<double, double, double> &info, cudaStream_t cuda_stream);

#define REGISTER_OPTIMIZER_OP_CUDA_FUNC_INT_TYPE(Op)                                                   \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, int8_t, int8_t, int8_t>(               \
    const size_t num, const OptimizerInfo<int8_t, int8_t, int8_t> &info, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, int16_t, int16_t, int16_t>(            \
    const size_t num, const OptimizerInfo<int16_t, int16_t, int16_t> &info, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, int32_t, int32_t, int32_t>(            \
    const size_t num, const OptimizerInfo<int32_t, int32_t, int32_t> &info, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, int64_t, int64_t, int64_t>(            \
    const size_t num, const OptimizerInfo<int64_t, int64_t, int64_t> &info, cudaStream_t cuda_stream);

#define REGISTER_OPTIMIZER_OP_CUDA_FUNC_UINT_TYPE(Op)                                                     \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, uint8_t, uint8_t, uint8_t>(               \
    const size_t num, const OptimizerInfo<uint8_t, uint8_t, uint8_t> &info, cudaStream_t cuda_stream);    \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, uint16_t, uint16_t, uint16_t>(            \
    const size_t num, const OptimizerInfo<uint16_t, uint16_t, uint16_t> &info, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, uint32_t, uint32_t, uint32_t>(            \
    const size_t num, const OptimizerInfo<uint32_t, uint32_t, uint32_t> &info, cudaStream_t cuda_stream); \
  template CUDA_LIB_EXPORT cudaError_t OptimizerOpsCudaFunc<Op, uint64_t, uint64_t, uint64_t>(            \
    const size_t num, const OptimizerInfo<uint64_t, uint64_t, uint64_t> &info, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_OPTIMIZER_OPS_COMMON_CUH_
