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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/soft_shrink_impl.cuh"
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementswise_op_impl.cuh"

template <typename T, typename IsInteger = void>
struct SoftShrinkFunctor {
  T positive_lambd_;
  T negative_lambd_;
  T zero_;
  explicit SoftShrinkFunctor(float lambd)
      : positive_lambd_(static_cast<T>(lambd)), negative_lambd_(static_cast<T>(-1 * lambd)), zero_(static_cast<T>(0)) {}
  __device__ __forceinline__ T operator()(T x) const {
    return (x > positive_lambd_) ? (x - positive_lambd_) : ((x < negative_lambd_) ? (x + positive_lambd_) : (zero_));
  }
};

template <>
struct SoftShrinkFunctor<half> {
  half positive_lambd_;
  half negative_lambd_;
  half zero_;
  explicit SoftShrinkFunctor(float lambd)
      : positive_lambd_(static_cast<half>(lambd)),
        negative_lambd_(static_cast<half>(-1 * lambd)),
        zero_(static_cast<half>(0)) {}
  __device__ __forceinline__ half operator()(half x) const {
    return (x > positive_lambd_) ? (x - positive_lambd_) : ((x < negative_lambd_) ? (x + positive_lambd_) : (zero_));
  }
};

template <typename T, typename IsInteger = void>
struct SoftShrinkGradFunctor {
  T positive_lambd_;
  T negative_lambd_;
  T zero_;
  explicit SoftShrinkGradFunctor(float lambd)
      : positive_lambd_(static_cast<T>(lambd)), negative_lambd_(static_cast<T>(-1 * lambd)), zero_(static_cast<T>(0)) {}
  __device__ __forceinline__ T operator()(T x1, T x2) const {
    return (x2 >= negative_lambd_ && x2 <= positive_lambd_) ? zero_ : x1;
  }
};

template <>
struct SoftShrinkGradFunctor<half> {
  half positive_lambd_;
  half negative_lambd_;
  half zero_;
  explicit SoftShrinkGradFunctor(float lambd)
      : positive_lambd_(static_cast<half>(lambd)),
        negative_lambd_(static_cast<half>(-1 * lambd)),
        zero_(static_cast<half>(0)) {}
  __device__ __forceinline__ half operator()(half x1, half x2) const {
    return (x2 >= negative_lambd_ && x2 <= positive_lambd_) ? zero_ : x1;
  }
};

template <typename T>
void SoftShrink(const size_t &size, const T *input, const float lambd, T *output, const uint32_t &device_id,
                cudaStream_t cuda_stream) {
  SoftShrinkFunctor<T> functor{lambd};
  cuda::elementwise::Unary(functor, (uint)(size), output, input, cuda_stream);
}

template <typename T>
void SoftShrinkGrad(const size_t &size, const T *dy_addr, const T *x_addr, const float lambd, T *dx_addr,
                    const uint32_t &device_id, cudaStream_t cuda_stream) {
  SoftShrinkGradFunctor<T> functor{lambd};
  cuda::elementwise::Binary(functor, (uint)(size), dx_addr, dy_addr, x_addr, cuda_stream);
}

template CUDA_LIB_EXPORT void SoftShrink(const size_t &size, const half *input, const float lambd, half *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrink(const size_t &size, const float *input, const float lambd, float *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrink(const size_t &size, const int *input, const float lambd, int *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrink(const size_t &size, const int64_t *input, const float lambd, int64_t *output,
                                         const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void SoftShrinkGrad(const size_t &size, const half *dy_addr, const half *x_addr,
                                             const float lambd, half *dx_addr, const uint32_t &device_id,
                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrinkGrad(const size_t &size, const float *dy_addr, const float *x_addr,
                                             const float lambd, float *dx_addr, const uint32_t &device_id,
                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrinkGrad(const size_t &size, const int *dy_addr, const int *x_addr,
                                             const float lambd, int *dx_addr, const uint32_t &device_id,
                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SoftShrinkGrad(const size_t &size, const int64_t *dy_addr, const int64_t *x_addr,
                                             const float lambd, int64_t *dx_addr, const uint32_t &device_id,
                                             cudaStream_t cuda_stream);
