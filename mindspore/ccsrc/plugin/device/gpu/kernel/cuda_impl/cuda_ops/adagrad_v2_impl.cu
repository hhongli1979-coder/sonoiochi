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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/adagrad_v2_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
__device__ __forceinline__ T SqrtFunc(T input) {
  return sqrt(input);
}

template <>
__device__ __forceinline__ half SqrtFunc(half input) {
  return hsqrt(input);
}

// template <typename T, typename S, typename G>
// __global__ void ApplyAdagradV2Kernel(const size_t size,
//                                    const float epsilon,
//                                    const bool update_slots,
//                                    T *variable,
//                                    T *accumulation,
//                                    const S *learning_rate,
//                                    const G *gradient) {
//   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
//     if (update_slots) {
//       accumulation[i] += gradient[i] * gradient[i];
//     }
//     variable[i] -= learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + epsilon));
//   }
// }

template <typename T, typename S>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   T *variable,
                                   T *accumulation,
                                   const S *learning_rate,
                                   const T *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + epsilon));
  }
}


template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   half *variable,
                                   half *accumulation,
                                   const half *learning_rate,
                                   const half *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + __float2half(epsilon)));
  }
}

template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   half *variable,
                                   half *accumulation,
                                   const float *learning_rate,
                                   const half *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= __float2half(learning_rate[0]) * gradient[i] / (SqrtFunc(accumulation[i] + __float2half(epsilon)));
  }
}

template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   half *variable,
                                   half *accumulation,
                                   const double *learning_rate,
                                   const half *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= __double2half(learning_rate[0]) * gradient[i] / (SqrtFunc(accumulation[i] + __float2half(epsilon)));
  }
}


template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   double *variable,
                                   double *accumulation,
                                   const half *learning_rate,
                                   const double *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= (double)learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + (double)epsilon));
  }
}


template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   double *variable,
                                   double *accumulation,
                                   const float *learning_rate,
                                   const double *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= (double)learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + (double)epsilon));
  }
}


// template <>
// __global__ void ApplyAdagradV2Kernel(const size_t size,
//                                    const float epsilon,
//                                    const bool update_slots,
//                                    half *variable,
//                                    half *accumulation,
//                                    const half *learning_rate,
//                                    const float *gradient) {
//   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
//     if (update_slots) {
//       accumulation[i] += __float2half(gradient[i]) * __float2half(gradient[i]);
//     }
//     variable[i] -= learning_rate[0] * __float2half(gradient[i]) / (SqrtFunc(accumulation[i] + __float2half(epsilon)));
//   }
// }


// template <>
// __global__ void ApplyAdagradV2Kernel(const size_t size,
//                                    const float epsilon,
//                                    const bool update_slots,
//                                    half *variable,
//                                    half *accumulation,
//                                    const float *learning_rate,
//                                    const float *gradient) {
//   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
//     if (update_slots) {
//       accumulation[i] += __float2half(gradient[i]) * __float2half(gradient[i]);
//     }
//     variable[i] -= __float2half(learning_rate[0]) * __float2half(gradient[i]) /
//                                 (SqrtFunc(accumulation[i] + __float2half(epsilon)));
//   }
// }


// template <>
// __global__ void ApplyAdagradV2Kernel(const size_t size,
//                                    const float epsilon,
//                                    const bool update_slots,
//                                    float *variable,
//                                    float *accumulation,
//                                    const float *learning_rate,
//                                    const half *gradient) {
//   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
//     if (update_slots) {
//       accumulation[i] += __half2float(gradient[i]) * __half2float(gradient[i]);
//     }
//     variable[i] -= learning_rate[0] * __half2float(gradient[i]) / (SqrtFunc(accumulation[i] + epsilon));
//   }
// }

template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   float *variable,
                                   float *accumulation,
                                   const half *learning_rate,
                                   const float *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= __half2float(learning_rate[0]) * gradient[i] / (SqrtFunc(accumulation[i] + epsilon));
  }
}

template <>
__global__ void ApplyAdagradV2Kernel(const size_t size,
                                   const float epsilon,
                                   const bool update_slots,
                                   float *variable,
                                   float *accumulation,
                                   const double *learning_rate,
                                   const float *gradient) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    if (update_slots) {
      accumulation[i] += gradient[i] * gradient[i];
    }
    variable[i] -= learning_rate[0] * gradient[i] / (SqrtFunc(accumulation[i] + epsilon));
  }
}

// template <>
// __global__ void ApplyAdagradV2Kernel(const size_t size,
//                                    const float epsilon,
//                                    const bool update_slots,
//                                    float *variable,
//                                    float *accumulation,
//                                    const half *learning_rate,
//                                    const half *gradient) {
//   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
//     if (update_slots) {
//       accumulation[i] += __half2float(gradient[i]) * __half2float(gradient[i]);
//     }
//     variable[i] -= __half2float(learning_rate[0]) * __half2float(gradient[i]) / (SqrtFunc(accumulation[i] + epsilon));
//   }
// }

// template <typename T, typename S, typename G>
// void ApplyAdagradV2(const size_t size,
//                   const float epsilon,
//                   const bool update_slots,
//                   T *variable,
//                   T *accumulation,
//                   const S *learning_rate,
//                   const G *gradient,
//                   const uint32_t &device_id,
//                   cudaStream_t cuda_stream) {
//   ApplyAdagradV2Kernel<<< CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
//           size, epsilon, update_slots, variable, accumulation, learning_rate, gradient);
// }

template <typename T, typename S>
void ApplyAdagradV2(const size_t size,
                  const float epsilon,
                  const bool update_slots,
                  T *variable,
                  T *accumulation,
                  const S *learning_rate,
                  const T *gradient,
                  const uint32_t &device_id,
                  cudaStream_t cuda_stream) {
  ApplyAdagradV2Kernel<<< CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
          size, epsilon, update_slots, variable, accumulation, learning_rate, gradient);
}

// template CUDA_LIB_EXPORT void ApplyAdagradV2<double, double, double>(const size_t size,
//                                                                 const float epsilon,
//                                                                 const bool update_slots,
//                                                                 double *variable,
//                                                                 double *accumulation,
//                                                                 const double *learning_rate,
//                                                                 const double *gradient,
//                                                                 const uint32_t &device_id,
//                                                                 cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<float, float, float>(const size_t size,
//                                                                 const float epsilon,
//                                                                 const bool update_slots,
//                                                                 float *variable,
//                                                                 float *accumulation,
//                                                                 const float *learning_rate,
//                                                                 const float *gradient,
//                                                                 const uint32_t &device_id,
//                                                                 cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<float, float, half>(const size_t size,
//                                                                const float epsilon,
//                                                                const bool update_slots,
//                                                                float *variable,
//                                                                float *accumulation,
//                                                                const float *learning_rate,
//                                                                const half *gradient,
//                                                                const uint32_t &device_id,
//                                                                cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<float, half, float>(const size_t size,
//                                                                const float epsilon,
//                                                                const bool update_slots,
//                                                                float *variable,
//                                                                float *accumulation,
//                                                                const half *learning_rate,
//                                                                const float *gradient,
//                                                                const uint32_t &device_id,
//                                                                cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<float, half, half>(const size_t size,
//                                                                const float epsilon,
//                                                                const bool update_slots,
//                                                                float *variable,
//                                                                float *accumulation,
//                                                                const half *learning_rate,
//                                                                const half *gradient,
//                                                                const uint32_t &device_id,
//                                                                cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<half, half, half>(const size_t size,
//                                                              const float epsilon,
//                                                              const bool update_slots,
//                                                              half *variable,
//                                                              half *accumulation,
//                                                              const half *learning_rate,
//                                                              const half *gradient,
//                                                              const uint32_t &device_id,
//                                                              cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<half, float, float>(const size_t size,
//                                                                const float epsilon,
//                                                                const bool update_slots,
//                                                                half *variable,
//                                                                half *accumulation,
//                                                                const float *learning_rate,
//                                                                const float *gradient,
//                                                                const uint32_t &device_id,
//                                                                cudaStream_t cuda_stream);


// template CUDA_LIB_EXPORT void ApplyAdagradV2<half, float, half>(const size_t size,
//                                                               const float epsilon,
//                                                               const bool update_slots,
//                                                               half *variable,
//                                                               half *accumulation,
//                                                               const float *learning_rate,
//                                                               const half *gradient,
//                                                               const uint32_t &device_id,
//                                                               cudaStream_t cuda_stream);

// template CUDA_LIB_EXPORT void ApplyAdagradV2<half, half, float>(const size_t size,
//                                                               const float epsilon,
//                                                               const bool update_slots,
//                                                               half *variable,
//                                                               half *accumulation,
//                                                               const half *learning_rate,
//                                                               const float *gradient,
//                                                               const uint32_t &device_id,
//                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<double, double>(const size_t size,
                                                                const float epsilon,
                                                                const bool update_slots,
                                                                double *variable,
                                                                double *accumulation,
                                                                const double *learning_rate,
                                                                const double *gradient,
                                                                const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<float, float>(const size_t size,
                                                                const float epsilon,
                                                                const bool update_slots,
                                                                float *variable,
                                                                float *accumulation,
                                                                const float *learning_rate,
                                                                const float *gradient,
                                                                const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<half, half>(const size_t size,
                                                               const float epsilon,
                                                               const bool update_slots,
                                                               half *variable,
                                                               half *accumulation,
                                                               const half *learning_rate,
                                                               const half *gradient,
                                                               const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<float, half>(const size_t size,
                                                               const float epsilon,
                                                               const bool update_slots,
                                                               float *variable,
                                                               float *accumulation,
                                                               const half *learning_rate,
                                                               const float *gradient,
                                                               const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<half, float>(const size_t size,
                                                               const float epsilon,
                                                               const bool update_slots,
                                                               half *variable,
                                                               half *accumulation,
                                                               const float *learning_rate,
                                                               const half *gradient,
                                                               const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<half, double>(const size_t size,
                                                             const float epsilon,
                                                             const bool update_slots,
                                                             half *variable,
                                                             half *accumulation,
                                                             const double *learning_rate,
                                                             const half *gradient,
                                                             const uint32_t &device_id,
                                                             cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<double, float>(const size_t size,
                                                               const float epsilon,
                                                               const bool update_slots,
                                                               double *variable,
                                                               double*accumulation,
                                                               const float *learning_rate,
                                                               const double *gradient,
                                                               const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);


template CUDA_LIB_EXPORT void ApplyAdagradV2<double, half>(const size_t size,
                                                              const float epsilon,
                                                              const bool update_slots,
                                                              double *variable,
                                                              double *accumulation,
                                                              const half *learning_rate,
                                                              const double *gradient,
                                                              const uint32_t &device_id,
                                                              cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void ApplyAdagradV2<float, double>(const size_t size,
                                                              const float epsilon,
                                                              const bool update_slots,
                                                              float *variable,
                                                              float *accumulation,
                                                              const double *learning_rate,
                                                              const float *gradient,
                                                              const uint32_t &device_id,
                                                              cudaStream_t cuda_stream);
