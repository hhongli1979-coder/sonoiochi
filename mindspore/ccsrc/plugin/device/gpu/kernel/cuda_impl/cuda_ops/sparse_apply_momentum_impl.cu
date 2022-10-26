/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include <iostream>
#include <typeinfo>
#include <algorithm>
#include "sparse_apply_momentum_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T, typename S>
__global__ void SparseApplyMomentumKernel(
    const size_t size, const size_t indices_size, T *var, T *accum,
    const T *lr, const T *grad, const S *indices,
    const T *momentum, T *var_out) {
    const int inner_size = static_cast<int>(size / indices_size);
    for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
      var_out[pos] = var[pos];
      const int index = pos / inner_size;
      const int inner_pos = pos % inner_size;
      const int grad_pos = pos;
      const int cur_pos = indices[index] * inner_size + inner_pos;

      accum[cur_pos] = static_cast<T>(*momentum) * accum[cur_pos] + grad[grad_pos];
      var[cur_pos] = var[cur_pos] - static_cast<T>(*lr) * grad[grad_pos] +
                     static_cast<T>(*lr) * static_cast<T>(*momentum) * accum[cur_pos];
      var_out[cur_pos] = var[cur_pos];
    }
}

template <typename T, typename S>
__global__ void SparseApplyMomentumKernel_(
    const size_t size, const size_t indices_size, T *var, T *accum,
    const T *lr, const T *grad, const S *indices,
    const T *momentum, T *var_out) {
    const int inner_size = static_cast<int>(size / indices_size);
    for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
      var_out[pos] = var[pos];
      const int index = pos / inner_size;
      const int inner_pos = pos % inner_size;
      const int grad_pos = pos;
      const int cur_pos = indices[index] * inner_size + inner_pos;

      accum[cur_pos] = static_cast<T>(*momentum) * accum[cur_pos] + grad[grad_pos];
      var[cur_pos] = var[cur_pos] - static_cast<T>(*lr) * accum[cur_pos];
      var_out[cur_pos] = var[cur_pos];
    }
}

template <typename T, typename S>
void CalSparseApplyMomentum(const size_t size, const size_t indices_size, T *var, T *accum,
    const T *lr, const T *grad, const S *indices,
    const T *momentum, const bool use_nesterov, T *var_out, const uint32_t &device_id,
    cudaStream_t cuda_stream) {
    if (use_nesterov) {
      SparseApplyMomentumKernel<<<1, 1, 0, cuda_stream>>>(
      size, indices_size, var, accum, lr, grad, indices, momentum, var_out);
    } else {
      SparseApplyMomentumKernel_<<<1, 1, 0, cuda_stream>>>(
      size, indices_size, var, accum, lr, grad, indices, momentum, var_out);
    }
}

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<half, int32_t>(const size_t size, const size_t indices_size,
                                                                    half *var, half *accum,
                                                                    const half *lr, const half *grad,
                                                                    const int32_t *indices, const half *momentum,
                                                                    const bool use_nesterov, half *var_out,
                                                                    const uint32_t &device_id,
                                                                    cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<float, int32_t>(const size_t size, const size_t indices_size,
                                                                     float *var, float *accum,
                                                                     const float *lr, const float *grad,
                                                                     const int32_t *indices, const float *momentum,
                                                                     const bool use_nesterov, float *var_out,
                                                                     const uint32_t &device_id,
                                                                     cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<double, int32_t>(const size_t size, const size_t indices_size,
                                                                      double *var, double *accum,
                                                                      const double *lr, const double *grad,
                                                                      const int32_t *indices, const double *momentum,
                                                                      const bool use_nesterov, double *var_out,
                                                                      const uint32_t &device_id,
                                                                      cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<half, int64_t>(const size_t size, const size_t indices_size,
                                                                    half *var, half *accum,
                                                                    const half *lr, const half *grad,
                                                                    const int64_t *indices, const half *momentum,
                                                                    const bool use_nesterov, half *var_out,
                                                                    const uint32_t &device_id,
                                                                    cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<float, int64_t>(const size_t size, const size_t indices_size,
                                                                     float *var, float *accum,
                                                                     const float *lr, const float *grad,
                                                                     const int64_t *indices, const float *momentum,
                                                                     const bool use_nesterov, float *var_out,
                                                                     const uint32_t &device_id,
                                                                     cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSparseApplyMomentum<double, int64_t>(const size_t size, const size_t indices_size,
                                                                      double *var, double *accum,
                                                                      const double *lr, const double *grad,
                                                                      const int64_t *indices, const double *momentum,
                                                                      const bool use_nesterov, double *var_out,
                                                                      const uint32_t &device_id,
                                                                      cudaStream_t cuda_stream);
