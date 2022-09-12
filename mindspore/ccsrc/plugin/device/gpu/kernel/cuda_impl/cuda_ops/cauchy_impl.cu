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

#include <curand_kernel.h>
#include "include/cuda_fp16.h"
#include "cauchy_impl.cuh"
#include <cstdio>
__global__ void CauchyKernel(float *input, uint64_t seed, const float median, const float sigma, const size_t count){
  curandStatePhilox4_32_10_t state;
  auto rand = curand_uniform4(&state);
  curand_init(seed, 0, blockIdx.x * blockDim.x + threadIdx.x, &state);
  size_t j = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (count); i += blockDim.x * gridDim.x) {
    if (j > 3){
      j = 0;
      curand_init(seed, 0, i, &state);
      rand = curand_uniform4(&state);
    }
    input[i] = median + sigma * tanf(static_cast<float>(M_PI) * ((&rand.x)[j++] -  static_cast<float>(0.5)));
  }
}

void Cauchy(float *input, uint64_t seed, const float median, const float sigma, const size_t count, uint32_t device_id, cudaStream_t cuda_stream){
  auto blocks = CUDA_BLOCKS(device_id, count);
  auto threads = CUDA_THREADS(device_id);
  // auto threads = count / blocks + 1;
  printf("blocks:%d, threads:%d\n", blocks, threads);
  CauchyKernel<<<blocks, threads, 0, cuda_stream>>>(input, seed, median, sigma, count);
  return;
}