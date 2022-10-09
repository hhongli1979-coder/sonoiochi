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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/adagrad_impl.cuh"
#include "include/cuda_fp16.h"
#include<typeinfo>

template <typename T>
__device__ __forceinline__ T SqrtFunc(T input) {
  return sqrt(input);
}

template <>
__device__ __forceinline__ half SqrtFunc(half input) {
  return hsqrt(input);
}

template <typename T, typename S, typename G>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const S *learning_rate,
                                   const G *gradient,
                                   T *variable,
                                   T *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= learning_rate[0] * gradient[i] / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const float *learning_rate,
                                   const half *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= __float2half(learning_rate[0]) * gradient[i] / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const float *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += __half2float(gradient[i] * gradient[i]);
    }
    variable[i] -= __half2float(learning_rate[0]) * gradient[i] / __half2float(SqrtFunc(accumulation[i]));
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const half *gradient,
                                   float *variable,
                                   float *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += __half2float(gradient[i]) * __half2float(gradient[i]);
    }
    variable[i] -= __half2float(learning_rate[0]) * __half2float(gradient[i]) / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const float *learning_rate,
                                   const half *gradient,
                                   float *variable,
                                   float *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += __half2float(gradient[i]) * __half2float(gradient[i]);
    }
    variable[i] -= learning_rate[0] * __half2float(gradient[i]) / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const float *gradient,
                                   float *variable,
                                   float *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= __half2float(learning_rate[0]) * gradient[i] / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const float *learning_rate,
                                   const float *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += __float2half(gradient[i]) * __float2half(gradient[i]);
    }
    variable[i] -= __float2half(learning_rate[0]) * __float2half(gradient[i]) / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const double *learning_rate,
                                   const double *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += __double2half(gradient[i] * gradient[i]);
    }
    variable[i] -= __double2half(learning_rate[0] * gradient[i] / SqrtFunc(static_cast<double>(accumulation[i])));
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const double *gradient,
                                   double *variable,
                                   double *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= static_cast<double>(learning_rate[0]) * gradient[i] / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const double *learning_rate,
                                   const half *gradient,
                                   double *variable,
                                   double *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += static_cast<double>(gradient[i]) * static_cast<double>(gradient[i]);
    }
    variable[i] -= learning_rate[0] * static_cast<double>(gradient[i]) / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const half *gradient,
                                   double *variable,
                                   double *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += static_cast<double>(gradient[i]) * static_cast<double>(gradient[i]);
    }
    variable[i] -= static_cast<double>(learning_rate[0]) * static_cast<double>(gradient[i]) / SqrtFunc(accumulation[i]);
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const double *learning_rate,
                                   const half *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= static_cast<half>(learning_rate[0] * static_cast<double>(gradient[i]) / SqrtFunc(static_cast<double>(accumulation[i])));
  }
}

template <>
__global__ void ApplyAdagradKernel(const size_t size,
                                   const bool update_slots,
                                   const half *learning_rate,
                                   const double *gradient,
                                   half *variable,
                                   half *accumulation) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += static_cast<half>(gradient[i] * gradient[i]);
    }
    variable[i] -= static_cast<half>(static_cast<double>(learning_rate[0]) * gradient[i] / SqrtFunc(static_cast<double>(accumulation[i])));
  }
}


template <typename T, typename S, typename G>
void ApplyAdagrad(const size_t size,
                  const bool update_slots,
                  const S *learning_rate,
                  const G *gradient,
                  T *variable,
                  T *accumulation,
                  cudaStream_t cuda_stream) {
  ApplyAdagradKernel<<< GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(
          size, update_slots, learning_rate, gradient, variable, accumulation);
}

template CUDA_LIB_EXPORT void ApplyAdagrad<float, float, float>(const size_t size,
                                                                const bool update_slots,
                                                                const float *learning_rate,
                                                                const float *gradient,
                                                                float *variable,
                                                                float *accumulation,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, half, half>(const size_t size,
                                                             const bool update_slots,
                                                             const half *learning_rate,
                                                             const half *gradient,
                                                             half *variable,
                                                             half *accumulation,
                                                             cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, float, half>(const size_t size,
                                                              const bool update_slots,
                                                              const float *learning_rate,
                                                              const half *gradient,
                                                              half *variable,
                                                              half *accumulation,
                                                              cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, half, float>(const size_t size,
                                                              const bool update_slots,
                                                              const half *learning_rate,
                                                              const float *gradient,
                                                              half *variable,
                                                              half *accumulation,
                                                              cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, half, half>(const size_t size,
                                                              const bool update_slots,
                                                              const half *learning_rate,
                                                              const half *gradient,
                                                              float *variable,
                                                              float *accumulation,
                                                              cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, float, half>(const size_t size,
                                                               const bool update_slots,
                                                               const float *learning_rate,
                                                               const half *gradient,
                                                               float *variable,
                                                               float *accumulation,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, half, float>(const size_t size,
                                                               const bool update_slots,
                                                               const half *learning_rate,
                                                               const float *gradient,
                                                               float *variable,
                                                               float *accumulation,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, float, float>(const size_t size,
                                                               const bool update_slots,
                                                               const float *learning_rate,
                                                               const float *gradient,
                                                               half *variable,
                                                               half *accumulation,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void ApplyAdagrad<double, double, double>(const size_t size,
                                                                   const bool update_slots,
                                                                   const double *learning_rate,
                                                                   const double *gradient,
                                                                   double *variable,
                                                                   double *accumulation,
                                                                   cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, double, float>(const size_t size,
                                                                  const bool update_slots,
                                                                  const double *learning_rate,
                                                                  const float *gradient,
                                                                  double *variable,
                                                                  double *accumulation,
                                                                  cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, float, double>(const size_t size,
                                                                  const bool update_slots,
                                                                  const float *learning_rate,
                                                                  const double *gradient,
                                                                  double *variable,
                                                                  double *accumulation,
                                                                  cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, double, double>(const size_t size,
                                                                  const bool update_slots,
                                                                  const double *learning_rate,
                                                                  const double *gradient,
                                                                  float *variable,
                                                                  float *accumulation,
                                                                  cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, float, double>(const size_t size,
                                                                 const bool update_slots,
                                                                 const float *learning_rate,
                                                                 const double *gradient,
                                                                 float *variable,
                                                                 float *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, float, float>(const size_t size,
                                                                 const bool update_slots,
                                                                 const float *learning_rate,
                                                                 const float *gradient,
                                                                 double *variable,
                                                                 double *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<float, double, float>(const size_t size,
                                                                 const bool update_slots,
                                                                 const double *learning_rate,
                                                                 const float *gradient,
                                                                 float *variable,
                                                                 float *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, double, double>(const size_t size,
                                                                 const bool update_slots,
                                                                 const double *learning_rate,
                                                                 const double *gradient,
                                                                 half *variable,
                                                                 half *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, half, double>(const size_t size,
                                                                 const bool update_slots,
                                                                 const half *learning_rate,
                                                                 const double *gradient,
                                                                 double *variable,
                                                                 double *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, double, half>(const size_t size,
                                                                 const bool update_slots,
                                                                 const double *learning_rate,
                                                                 const half *gradient,
                                                                 double *variable,
                                                                 double *accumulation,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<double, half, half>(const size_t size,
                                                               const bool update_slots,
                                                               const half *learning_rate,
                                                               const half *gradient,
                                                               double *variable,
                                                               double *accumulation,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, double, half>(const size_t size,
                                                               const bool update_slots,
                                                               const double *learning_rate,
                                                               const half *gradient,
                                                               half *variable,
                                                               half *accumulation,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagrad<half, half, double>(const size_t size,
                                                               const bool update_slots,
                                                               const half *learning_rate,
                                                               const double *gradient,
                                                               half *variable,
                                                               half *accumulation,
                                                               cudaStream_t cuda_stream);
