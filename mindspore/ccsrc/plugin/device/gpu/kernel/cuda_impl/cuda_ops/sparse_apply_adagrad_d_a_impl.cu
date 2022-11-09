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
#include<iostream>
#include <algorithm>
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_apply_adagrad_d_a_impl.cuh"

template <typename T>
__device__ __forceinline__ T SqrtFunc(T input) {
  return sqrt(input);
}

template <>
__device__ __forceinline__ half SqrtFunc(half input) {
  return hsqrt(input);
}

template <typename T>
__device__ __forceinline__ T AbsFunc(T x) {
  return abs(x);
}

template <>
__device__ __forceinline__ half AbsFunc(half x) {
  return abs(__half2float(x));
}

template <typename T>
__device__ __forceinline__ T MaxFunc(T x, T y) {
  return max(x, y);
}

template <>
__device__ __forceinline__ half MaxFunc(half x, half y) {
  return max(__half2float(x), __half2float(y));
}

template <typename T>
__device__ __forceinline__ T Sign(T num) {
  if (num > static_cast<T>(0.0)) {
    return static_cast<T>(1.0);
  } else if (num == static_cast<T>(0.0)) {
    return static_cast<T>(0.0);
  } else {
    return static_cast<T>(-1.0);
  }
}

template <typename T, typename S, typename S2>
__global__ void SparseApplyAdagradDAKernel(const size_t batch_size, const size_t indices_size,
                                     const size_t size, T *var, T * accum, T *squared_accum,
                                     const T *grad, const S *indices, const T *lr,
                                     const T *l1, const T *l2, const S2 *global_step,
                                     T *output_var) {
  T zero = static_cast<T>(0.0);
  T minus_one = static_cast<T>(-1);
  for (size_t i = 0; i < size; i++) {
    output_var[i] = var[i];
  }

  for (size_t b = 0; b < batch_size; b++) {
    const int inner_size = static_cast<int>(size / indices_size);
    for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += gridDim.x * blockDim.x) {
        const int index = pos / inner_size;
        const int inner_pos = pos % inner_size;
        const int grad_pos = pos;
        const int cur_pos = indices[index] * inner_size + inner_pos;

      accum[cur_pos] += grad[grad_pos];
      squared_accum[cur_pos] += grad[grad_pos] * grad[grad_pos];
      T tmp_val;
      if (l1[0] > zero) {
        T tmp_accum = AbsFunc(accum[cur_pos]) - l1[0] * static_cast<T>(static_cast<double>(global_step[0]));
        tmp_val = Sign(accum[cur_pos]) * MaxFunc(tmp_accum, zero);
      } else {
        tmp_val = accum[cur_pos];
      }
      auto x_value = minus_one * lr[0] * tmp_val;
      auto y_value = l2[0] * static_cast<T>(static_cast<double>(global_step[0])) * lr[0] +
      SqrtFunc(squared_accum[cur_pos]);
      output_var[cur_pos] = x_value / y_value;
    }
    var = var + size;
    accum = accum + size;
    grad = grad + size;
  }
}

template <typename T, typename S, typename S2>
void SparseApplyAdagradDA(const size_t batch_size, const size_t indices_size, const size_t size,
                    T *var, T * accum, T *squared_accum, const T *grad, const S *indices,
                    const T *lr, const T *l1, const T *l2, const S2 *global_step, T *output_var,
                    const uint32_t &device_id, cudaStream_t cuda_stream) {
  SparseApplyAdagradDAKernel<<<1, 1, 0, cuda_stream>>>(batch_size, indices_size, size,
    var, accum, squared_accum, grad, indices, lr, l1, l2, global_step, output_var);
}

template CUDA_LIB_EXPORT void SparseApplyAdagradDA<float, int32_t, int64_t>(const size_t batch_size,
                                                             const size_t indices_size, const size_t size, float *var,
                                                             float * accum, float *squared_accum, const float *grad,
                                                             const int32_t *indices,
                                                             const float *lr, const float *l1, const float *l2,
                                                             const int64_t *global_step, float *output_var,
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseApplyAdagradDA<float, int64_t, int64_t>(const size_t batch_size,
                                                             const size_t indices_size,
                                                             const size_t size, float *var,
                                                             float * accum, float *squared_accum, const float *grad,
                                                             const int64_t *indices,
                                                             const float *lr, const float *l1, const float *l2,
                                                             const int64_t *global_step, float *output_var,
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseApplyAdagradDA<half, int32_t, int64_t>(const size_t batch_size,
                                                            const size_t indices_size,
                                                            const size_t size, half *var,
                                                            half * accum, half *squared_accum, const half *grad,
                                                            const int32_t *indices,
                                                            const half *lr, const half *l1, const half *l2,
                                                            const int64_t *global_step, half *output_var,
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseApplyAdagradDA<half, int64_t, int64_t>(const size_t batch_size,
                                                            const size_t indices_size,
                                                            const size_t size, half *var,
                                                            half * accum, half *squared_accum, const half *grad,
                                                            const int64_t *indices,
                                                            const half *lr, const half *l1, const half *l2,
                                                            const int64_t *global_step, half *output_var,
                                                            const uint32_t &device_id, cudaStream_t cuda_stream);
