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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/xlogy_impl.cuh"
#include "include/cuda_fp16.h"
#include "math.h"

template <typename T,typename S,typename G>
__global__ void XlogyKernel(const int64_t size,
                            const T *x,
                            const S *y,
                                  G *output) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    output[i] = x[i] * log(y[i]);
  }
}

template <>
__global__ void XlogyKernel(const int64_t size,
                            const half *x,
                            const half *y,
                                  half *output) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    output[i] = 	__float2half(__half2float(x[i]) * log(__half2float(y[i])));
  }
}

template <>
__global__ void XlogyKernel(const int64_t size,
                            const float *x,
                            const float *y,
                                  float *output) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    output[i] = x[i] * log(y[i]);
  }
}

template <>
__global__ void XlogyKernel(const int64_t size,
                            const double *x,
                            const double *y,
                             double *output) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    output[i] = x[i] * log(y[i]);
  }
}


template <typename T,typename S,typename G>
void Xlogy(const int64_t size,
           const T *x,
           const S *y,
             G *output,
                  const uint32_t &device_id,
                  cudaStream_t cuda_stream) {
  XlogyKernel<<< CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
          size,x,y,output);
}



template CUDA_LIB_EXPORT void Xlogy<half, half, half>(const int64_t size,
								const half *x,
								const half *y,
                half *output,
                                                                const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void Xlogy<float, float, float>(const int64_t size,
								const float *x,
								const float *y,
                float *output,
                                                                const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void Xlogy<double, double, double>(const int64_t size,
								const double *x,
								const double *y,
                double *output,
                                                                const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);
