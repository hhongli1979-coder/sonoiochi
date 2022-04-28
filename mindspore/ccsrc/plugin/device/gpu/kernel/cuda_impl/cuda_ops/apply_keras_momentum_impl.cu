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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/apply_keras_momentum_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T, typename S>
__global__ void KerasMomentumKernel(const size_t size, const bool use_nesterov, T *variable, T *accumulation,
                                    const S *learning_rate, const T *gradient, const S *moment) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
    accumulation[i] = accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    if (use_nesterov) {
      variable[i] += accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    } else {
      variable[i] += accumulation[i];
    }
  }
}

template <>
__global__ void KerasMomentumKernel(const size_t size, const bool use_nesterov, float *variable, float *accumulation,
                                    const float *learning_rate, const float *gradient, const float *moment) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
    accumulation[i] = accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    if (use_nesterov) {
      variable[i] += accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    } else {
      variable[i] += accumulation[i];
    }
  }
}

template <>
__global__ void KerasMomentumKernel(const size_t size, const bool use_nesterov, half *variable, half *accumulation,
                                    const half *learning_rate, const half *gradient, const half *moment) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
    accumulation[i] = accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    if (use_nesterov) {
      variable[i] += accumulation[i] * moment[0] - gradient[i] * learning_rate[0];
    } else {
      variable[i] += accumulation[i];
    }
  }
}

template <>
__global__ void KerasMomentumKernel(const size_t size, const bool use_nesterov, float *variable, float *accumulation,
                                    const half *learning_rate, const float *gradient, const half *moment) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
    accumulation[i] = accumulation[i] * __half2float(moment[0]) - gradient[i] * __half2float(learning_rate[0]);
    if (use_nesterov) {
      variable[i] += accumulation[i] * __half2float(moment[0]) - gradient[i] * __half2float(learning_rate[0]);
    } else {
      variable[i] += accumulation[i];
    }
  }
}

template <typename T, typename S>
void ApplyKerasMomentum(const size_t size, const bool use_nesterov, T *variable, T *accumulation,
                        const S *learning_rate, const T *gradient, const S *moment, cudaStream_t stream) {
  KerasMomentumKernel<<<GET_BLOCKS(size), GET_THREADS, 0, stream>>>(size, use_nesterov, variable, accumulation,
                                                                    learning_rate, gradient, moment);
}

template CUDA_LIB_EXPORT void ApplyKerasMomentum<float, float>(const size_t size, const bool use_nesterov,
                                                               float *variable, float *accumulation,
                                                               const float *learning_rate, const float *gradient,
                                                               const float *moment, cudaStream_t stream);

template CUDA_LIB_EXPORT void ApplyKerasMomentum<half, half>(const size_t size, const bool use_nesterov, half *variable,
                                                             half *accumulation, const half *learning_rate,
                                                             const half *gradient, const half *moment,
                                                             cudaStream_t stream);

template CUDA_LIB_EXPORT void ApplyKerasMomentum<float, half>(const size_t size, const bool use_nesterov,
                                                              float *variable, float *accumulation,
                                                              const half *learning_rate, const float *gradient,
                                                              const half *moment, cudaStream_t stream);
