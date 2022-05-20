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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/erfinv_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
__global__ void ErfinvKernel(const size_t size, const T *input_addr, T *output_addr) {
  for (int64_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    float x = input_addr[pos];
    output_addr[pos] = erfinv(x);
  }
}

template <>
__global__ void ErfinvKernel(const size_t size, const half *input_addr, half *output_addr) {
  for (int64_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    float x = __half2float(input_addr[pos]);
    output_addr[pos] = __half2float(erfinv(x));
  }
}

template <typename T>
void Erfinv(const size_t size, const T *input_addr, T *output_addr, const uint32_t &device_id, cudaStream_t cuda_stream) {
  ErfinvKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input_addr, output_addr);
}

template <>
void Erfinv(const size_t size, const half *input_addr, half *output_addr, const uint32_t &device_id, cudaStream_t cuda_stream) {
  ErfinvKernel<half><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input_addr, output_addr);
}


template CUDA_LIB_EXPORT void Erfinv<float>(const size_t size, const float *input_addr, float *output_addr, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Erfinv<half>(const size_t size, const half *input_addr, half *output_addr,const uint32_t &device_id,  cudaStream_t cuda_stream);
