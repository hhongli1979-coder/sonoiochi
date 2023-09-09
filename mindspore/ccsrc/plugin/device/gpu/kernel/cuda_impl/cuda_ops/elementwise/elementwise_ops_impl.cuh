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
 * WITHOut_t WARRANTIES OR CONDITIONS OF ANY KInp_tD, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_IMPL_CUH_
#include <algorithm>
#include <type_traits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_vectorized_impl.cuh"

template <enum ElementwiseOpType Op, typename Inp_t, typename Out_t>
__global__ void UnaryNoVectorizedKernel(const UnaryFunc<Op, Inp_t, Out_t> functor, const size_t size,
                                        const Inp_t *input, Out_t *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = functor(input[pos]);
  }
  return;
}

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename Out_t>
__global__ void BinaryNoVectorizedKernel(const BinaryFunc<Op, In0_t, In1_t, Out_t> functor, const size_t size,
                                         const In0_t *in0, const In1_t *in1, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    out[pos] = functor(in0[pos], in1[pos]);
  }
  return;
}

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
__global__ void TernaryNoVectorizedKernel(const TernaryFunc<Op, In0_t, In1_t, In2_t, Out_t> functor, const size_t size,
                                          const In0_t *in0, const In1_t *in1, const In2_t *in2, Out_t *out) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    out[pos] = functor(in0[pos], in1[pos], in2[pos]);
  }
  return;
}

template <enum ElementwiseOpType Op, typename Inp_t, typename Out_t>
cudaError_t ElementwiseOpsUnaryCudaFunc(size_t num, const Inp_t *inp, Out_t *out, cudaStream_t stream) {
  UnaryFunc<Op, Inp_t, Out_t> func;
  if (num < 8 * 1024) {
    size_t thread_num = num > 1024 ? 1024 : num;
    auto num_blocks = CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, num, thread_num);
    UnaryNoVectorizedKernel<Op, Inp_t, Out_t><<<num_blocks, thread_num, 0, stream>>>(func, num, inp, out);
    return cudaPeekAtLastError();
  }
  return cuda::elementwise::UnaryInUnaryOut(func, static_cast<uint>(num), out, inp, stream);
}

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename Out_t>
cudaError_t ElementwiseOpsBinaryCudaFunc(const size_t num, const In0_t *in0, const In1_t *in1, Out_t *out,
                                         cudaStream_t stream) {
  BinaryFunc<Op, In0_t, In1_t, Out_t> func;
  if (num < 8 * 1024) {
    size_t thread_num = num > 1024 ? 1024 : num;
    auto num_blocks = CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, num, thread_num);
    BinaryNoVectorizedKernel<<<num_blocks, thread_num, 0, stream>>>(func, num, in0, in1, out);
    return cudaPeekAtLastError();
  }
  return cuda::elementwise::BinaryInUnaryOut(func, static_cast<uint>(num), out, in0, in1, stream);
}

template <enum ElementwiseOpType Op, typename In0_t, typename In1_t, typename In2_t, typename Out_t>
cudaError_t ElementwiseOpsTernaryCudaFunc(const size_t num, const In0_t *in0, const In1_t *in1, const In2_t *in2,
                                          Out_t *out, cudaStream_t stream) {
  TernaryFunc<Op, In0_t, In1_t, In2_t, Out_t> func;
  if (num < 8 * 1024) {
    size_t thread_num = num > 1024 ? 1024 : num;
    auto num_blocks = CUDA_BLOCKS_CAL(GET_CTX_DEVICE_ID, num, thread_num);
    TernaryNoVectorizedKernel<<<num_blocks, thread_num, 0, stream>>>(func, num, in0, in1, in2, out);
    return cudaPeekAtLastError();
  }
  return cuda::elementwise::TernaryInUnaryOut(func, static_cast<uint>(num), out, in0, in1, in2, stream);
}

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_ELEMENTWISE_OPS_IMPL_CUH_
