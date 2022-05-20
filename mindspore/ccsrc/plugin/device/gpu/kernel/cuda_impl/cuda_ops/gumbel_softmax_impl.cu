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

#include <stdint.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/gumbel_softmax_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"

template <typename T>
__global__ void GumbelKernel(int seed, T *logits, float tau, curandState *globalState, T *output, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (count); i += blockDim.x * gridDim.x) {
    curand_init(seed, i, 0, &globalState[i]);
    output[i] = (T)curand_uniform(&globalState[i]);
    output[i] = -logf(-logf(output[i]));
    output[i] = (logits[i] + output[i]) / tau;
  }
  return;
}
/**
template <>
__global__ void GumbelKernel(int seed, double *logits, float tau, curandState *globalState, double *output,
                             size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (count); i += blockDim.x * gridDim.x) {
    curand_init(seed, i, 0, &globalState[i]);
    output[i] = (T)curand_uniform_double(&globalState[i]);
    output[i] = -log(-log(output[i]));
    output[i] = (logits[i] + output[i]) / tau;
  }
  return;
}*/

template <typename T>
void GumbelForward(int seed, const T *logits, T *gumbels, float tau, curandState *globalState, size_t count, T *output,
                   uint32_t device_id, cudaStream_t cuda_stream) {
  int RNG_seed = 0;
  std::random_device rd;
  if (seed != 0) {
    RNG_seed = seed;
  } else {
    RNG_seed = static_cast<int>(rd());
  }

  GumbelKernel<<<CUDA_BLOCKS(device_id, count), CUDA_THREADS(device_id), 0, cuda_stream>>>(RNG_seed, logits, tau,
                                                                                           globalState, output, count);
}

template <typename T>
__global__ void TransToOnehotKernel(const T *input, const size_t bound, const size_t outer_size,
                                    const size_t inner_size, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
       pos += gridDim.x * blockDim.x) {
    size_t x = pos / inner_size % outer_size;
    size_t y = pos % inner_size;
    S idx = 0;
    size_t input_offset = x * bound * inner_size + 0 * inner_size + y;
    T max_data = input[input_offset];
    for (S i = 1; i < bound; i++) {
      input_offset = x * bound * inner_size + i * inner_size + y;
      auto input_data = input[input_offset];
      idx = input_data > max_data ? i : idx;
      max_data = input_data > max_data ? input_data : max_data;
    }
    output[x * bound * inner_size + idx * inner_size + y] = 1;
  }
  return;
}

template <typename T>
void TransToOnehotForward(const T *input, const size_t bound, const size_t outer_size, const size_t inner_size,
                          const T *output, int32_t device_id, cudaStream_t cuda_stream) {
  TransToOnehotKernel<<<CUDA_BLOCKS(device_id, outer_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    input, bound, outer_size, inner_size, output);
}

template CUDA_LIB_EXPORT void GumbelForward<float>(int seed, const float *logits, float *gumbels, float tau,
                                                   curandState *globalState, size_t count, float *output,
                                                   uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void GumbelForward<double>(int seed, const double *logits, double *gumbels, float tau,
                                                    curandState *globalState, size_t count, double *output,
                                                    uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void GumbelForward<half>(int seed, const half *logits, half *gumbels, float tau,
                                                  curandState *globalState, size_t count, half *output,
                                                  uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void TransToOnehotForward<double>(const double *input, const size_t bound,
                                                           const size_t outer_size, const size_t inner_size,
                                                           const double *output, int32_t device_id,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void TransToOnehotForward<float>(const float *input, const size_t bound,
                                                          const size_t outer_size, const size_t inner_size,
                                                          const float *output, int32_t device_id,
                                                          cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void TransToOnehotForward<half>(const half *input, const size_t bound, const size_t outer_size,
                                                         const size_t inner_size, const half *output, int32_t device_id,
                                                         cudaStream_t cuda_stream);
