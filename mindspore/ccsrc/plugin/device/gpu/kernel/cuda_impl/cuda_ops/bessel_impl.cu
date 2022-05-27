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

#include <cuda_runtime.h>
#include "bessel_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
__global__ void BesselY0(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = y0(input[pos]);
  }
  return;
}

template <typename T>
__global__ void BesselY1(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = y1(input[pos]);
  }
  return;
}

template <typename T>
void CalBesselY0(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselY0<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template <typename T>
void CalBesselY1(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselY1<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template CUDA_LIB_EXPORT void CalBesselY0<double>(const size_t size, const double *input, double *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselY0<float>(const size_t size, const float *input, float *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselY0<half>(const size_t size, const half *input, half *output,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselY1<double>(const size_t size, const double *input, double *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselY1<float>(const size_t size, const float *input, float *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselY1<half>(const size_t size, const half *input, half *output,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
