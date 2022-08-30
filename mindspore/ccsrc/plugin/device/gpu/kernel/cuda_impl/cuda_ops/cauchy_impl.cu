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
__global__ void CauchyKernel(float *input, const float median, const float sigma, const size_t count){
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (count); i += blockDim.x * gridDim.x) {
    curandStatePhilox4_32_10_t state;
    curand_init(0, i, 0, &state);
    auto val = curand_uniform(&state);
    input[i] = median + sigma * tanf(static_cast<float>(M_PI) * (val -  static_cast<float>(0.5)));
  }
}

void Cauchy(float *input, const float median, const float sigma, const size_t count, cudaStream_t cuda_stream){
    CauchyKernel<<<GET_BLOCKS(count), GET_THREADS, 0, cuda_stream>>>(input, median, sigma, count);
    return;
}