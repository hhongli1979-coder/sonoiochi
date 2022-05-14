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

#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/weight_decay_impl.cuh"

template <typename T, typename S>
__global__ void WeightDecay(const size_t nums, const T *weight, const T *gradient, const S *weight_decay,
                            const bool *decay_flag, T *output, size_t index) {
  T weight_decay_t = static_cast<T>(weight_decay[0]);
  if (decay_flag[index]) {
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nums; pos += blockDim.x * gridDim.x) {
      output[pos] = weight[pos] * weight_decay_t + gradient[pos];
    }
  } else {
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nums; pos += blockDim.x * gridDim.x) {
      output[pos] = gradient[pos];
    }
  }
}

template <typename T, typename S>
void WeightDecayKernel(const size_t &nums, const T *weight, const T *gradient, const S *weight_decay,
                       const bool *decay_flag, T *output, size_t index, cudaStream_t stream) {
  WeightDecay<<<(nums + 255) / 256, 256, 0, stream>>>(nums, weight, gradient, weight_decay, decay_flag, output, index);
  return;
}

template void WeightDecayKernel<float, float>(const size_t &nums, const float *weight, const float *gradient,
                                              const float *weight_decay, const bool *decay_flag, float *output,
                                              size_t index, cudaStream_t stream);
template void WeightDecayKernel<float, half>(const size_t &nums, const float *weight, const float *gradient,
                                             const half *weight_decay, const bool *decay_flag, float *output,
                                             size_t index, cudaStream_t stream);
template void WeightDecayKernel<half, float>(const size_t &nums, const half *weight, const half *gradient,
                                             const float *weight_decay, const bool *decay_flag, half *output,
                                             size_t index, cudaStream_t stream);
template void WeightDecayKernel<half, half>(const size_t &nums, const half *weight, const half *gradient,
                                            const half *weight_decay, const bool *decay_flag, half *output,
                                            size_t index, cudaStream_t stream);
