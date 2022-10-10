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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_apply_proximal_gradient_descent_impl.cuh"
#include <algorithm>
#include "include/cuda_fp16.h"

template <typename T>
__device__ __forceinline__ T MaxFunc(T x, T y) {
  return max(x, y);
}

template <>
__device__ __forceinline__ half MaxFunc(half x, half y) {
  return max(__half2float(x), __half2float(y));
}

template <typename T>
__device__ __forceinline__ T AbsFunc(T x) {
  return abs(x);
}

template <>
__device__ __forceinline__ half AbsFunc(half x) {
  return __float2half(abs(__half2float(x)));
}

template <typename T>
__device__ __forceinline__ T SgnFunc(T x) {
  return static_cast<T>(x != 0 ? (x > 0 ? 1 : -1) : 0);
}

template <>
__device__ __forceinline__ half SgnFunc(half x) {
  return __float2half(__half2float(x) != 0 ? (__half2float(x) > 0 ? 1 : -1) : 0);
}

template <typename T, typename S>
__global__ void SparseApplyProximalGradientDescentUpdate_1(const size_t batch_size, const size_t size,
                                                           const size_t indices_size, T *var, const T *alpha,
                                                           const T *l1, const T *l2, const T *grad, const S *indices,
                                                           T *var_out) {
  const int inner_size = static_cast<int>(size / indices_size);
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
      var_out[pos] = var[pos];
      const int index = pos / inner_size;
      const int inner_pos = pos % inner_size;
      const int grad_pos = pos;
      const int cur_pos = indices[index] * inner_size + inner_pos;
      auto prox_v = var[cur_pos];
      prox_v -= alpha[0] * grad[grad_pos];
      var[cur_pos] = SgnFunc(prox_v) * MaxFunc(AbsFunc(prox_v) - alpha[0] * l1[0], static_cast<T>(0.0)) /
            (static_cast<T>(1) + l2[0] * alpha[0]);
      var_out[cur_pos] = var[cur_pos];
  }
}

template <typename T, typename S>
__global__ void SparseApplyProximalGradientDescentUpdate_2(const size_t batch_size, const size_t size,
                                                           const size_t indices_size, T *var, const T *alpha,
                                                           const T *l1, const T *l2, const T *grad, const S *indices,
                                                           T *var_out) {
  const int inner_size = static_cast<int>(size / indices_size);
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
      var_out[pos] = var[pos];
      const int index = pos / inner_size;
      const int inner_pos = pos % inner_size;
      const int grad_pos = pos;
      const int cur_pos = indices[index] * inner_size + inner_pos;
      auto prox_v = var[cur_pos];
      prox_v -= alpha[0] * grad[grad_pos];
      var[cur_pos] = prox_v / (static_cast<T>(1) + l2[0] * alpha[0]);
      var_out[cur_pos] = var[cur_pos];
  }
}

template <typename T, typename S>
void CalSparseApplyProximalGradientDescent(const size_t batch_size, const size_t size,
                                           const size_t indices_size, T *var, const T *alpha,
                                           const T *l1, const T *l2, const T *grad, const S *indices, T *var_out,
                                           const uint32_t &device_id, cudaStream_t cuda_stream) {
  SparseApplyProximalGradientDescentUpdate_1<<<1, 1, 0, cuda_stream>>>(
        batch_size, size, indices_size, var, alpha, l1, l2, grad, indices, var_out);
}

template <typename T, typename S>
void CalSparseApplyProximalGradientDescent_2(const size_t batch_size, const size_t size,
                                             const size_t indices_size, T *var, const T *alpha,
                                             const T *l1, const T *l2, const T *grad, const S *indices, T *var_out,
                                             const uint32_t &device_id, cudaStream_t cuda_stream) {
  SparseApplyProximalGradientDescentUpdate_2<<<1, 1, 0, cuda_stream>>>(
        batch_size, size, indices_size, var, alpha, l1, l2, grad, indices, var_out);
}

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent<float, int32_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  float *var, const float *alpha,
                                                                  const float *l1, const float *l2,
                                                                  const float *grad, const int32_t *indices,
                                                                  float *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent<double, int32_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  double *var, const double *alpha,
                                                                  const double *l1, const double *l2,
                                                                  const double *grad, const int32_t *indices,
                                                                  double *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent<float, int64_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  float *var, const float *alpha,
                                                                  const float *l1, const float *l2,
                                                                  const float *grad, const int64_t *indices,
                                                                  float *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent<double, int64_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  double *var, const double *alpha,
                                                                  const double *l1, const double *l2,
                                                                  const double *grad, const int64_t *indices,
                                                                  double *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent_2<float, int32_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  float *var, const float *alpha,
                                                                  const float *l1, const float *l2,
                                                                  const float *grad, const int32_t *indices,
                                                                  float *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent_2<double, int32_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  double *var, const double *alpha,
                                                                  const double *l1, const double *l2,
                                                                  const double *grad, const int32_t *indices,
                                                                  double *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent_2<float, int64_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  float *var, const float *alpha,
                                                                  const float *l1, const float *l2,
                                                                  const float *grad, const int64_t *indices,
                                                                  float *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyProximalGradientDescent_2<double, int64_t>(const size_t batch_size,
                                                                  const size_t size, const size_t indices_size,
                                                                  double *var, const double *alpha,
                                                                  const double *l1, const double *l2,
                                                                  const double *grad, const int64_t *indices,
                                                                  double *var_out,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
