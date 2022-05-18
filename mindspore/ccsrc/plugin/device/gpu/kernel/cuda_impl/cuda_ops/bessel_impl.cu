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
__device__ __forceinline__ T bessel_i0(T x) {
  return static_cast<T>(bessel_i0(static_cast<float>(x)));
}

template <>
__device__ __forceinline__ float bessel_i0(float x) {
  return cyl_bessel_i0f(x);
}

template <>
__device__ __forceinline__ double bessel_i0(double x) {
  return cyl_bessel_i0(x);
}

template <typename T>
__device__ __forceinline__ T bessel_i0e(T x) {
  return static_cast<T>(bessel_i0e(static_cast<float>(x)));
}

template <>
__device__ __forceinline__ float bessel_i0e(float x) {
  x = fabsf(x);
  return cyl_bessel_i0f(x) / expf(x);
}

template <>
__device__ __forceinline__ double bessel_i0e(double x) {
  x = fabs(x);
  return cyl_bessel_i0(x) / exp(x);
}

template <typename T>
__device__ __forceinline__ T bessel_i1(T x) {
  return static_cast<T>(bessel_i1(static_cast<float>(x)));
}

template <>
__device__ __forceinline__ float bessel_i1(float x) {
  return cyl_bessel_i1f(x);
}

template <>
__device__ __forceinline__ double bessel_i1(double x) {
  return cyl_bessel_i1(x);
}

template <typename T>
__device__ __forceinline__ T bessel_i1e(T x) {
  return static_cast<T>(bessel_i1e(static_cast<float>(x)));
}

template <>
__device__ __forceinline__ float bessel_i1e(float x) {
  x = fabsf(x);
  return cyl_bessel_i1f(x) / expf(x);
}

template <>
__device__ __forceinline__ double bessel_i1e(double x) {
  x = fabs(x);
  return cyl_bessel_i1(x) / exp(x);
}

template <typename T>
__global__ void BesselI0(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = bessel_i0(input[pos]);
  }
  return;
}

template <typename T>
__global__ void BesselI0e(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = bessel_i0e(input[pos]);
  }
  return;
}

template <typename T>
__global__ void BesselI1(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = bessel_i1(input[pos]);
  }
  return;
}

template <typename T>
__global__ void BesselI1e(const size_t size, const T *input, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = bessel_i1e(input[pos]);
  }
  return;
}

template <typename T>
void CalBesselI0(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselI0<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template <typename T>
void CalBesselI0e(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselI0e<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template <typename T>
void CalBesselI1(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselI1<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template <typename T>
void CalBesselI1e(const size_t size, const T *input, T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  BesselI1e<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input, output);
  return;
}

template CUDA_LIB_EXPORT void CalBesselI0<double>(const size_t size, const double *input, double *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI0<float>(const size_t size, const float *input, float *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI0<half>(const size_t size, const half *input, half *output,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI0e<double>(const size_t size, const double *input, double *output,
                                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI0e<float>(const size_t size, const float *input, float *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI0e<half>(const size_t size, const half *input, half *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1<double>(const size_t size, const double *input, double *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1<float>(const size_t size, const float *input, float *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1<half>(const size_t size, const half *input, half *output,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1e<double>(const size_t size, const double *input, double *output,
                                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1e<float>(const size_t size, const float *input, float *output,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalBesselI1e<half>(const size_t size, const half *input, half *output,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);