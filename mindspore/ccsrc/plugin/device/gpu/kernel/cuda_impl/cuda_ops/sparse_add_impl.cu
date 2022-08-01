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

#include <stdint.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_add_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"

constexpr size_t kNumOfColumn = 2;

template <typename S>
__device__ void InitValue(S *whole_values) {
  *whole_values = 0;
}

template <>
__device__ void InitValue<cuComplex>(cuComplex *whole_values) {
  *whole_values = {0, 0};
}

template <>
__device__ void InitValue<cuDoubleComplex>(cuDoubleComplex *whole_values) {
  *whole_values = {0, 0};
}

template <typename S, typename K>
__device__ bool IsInLimit(S val, K limit) {
  return limit > std::abs(val);
}

template <typename K>
__device__ bool IsInLimit(cuComplex val, K limit) {
  return (limit * limit) > (val.x * val.x + val.y * val.y);
}

template <typename K>
__device__ bool IsInLimit(cuDoubleComplex val, K limit) {
  return (limit * limit) > (val.x * val.x + val.y * val.y);
}

template <typename S>
__device__ S AddImpl(S a, S b) {
  return a + b;
}

template <>
__device__ cuComplex AddImpl(cuComplex a, cuComplex b) {
  return cuCaddf(a, b);
}

template <>
__device__ cuDoubleComplex AddImpl(cuDoubleComplex a, cuDoubleComplex b) {
  return cuCadd(a, b);
}

template <typename T, typename S, typename K>
__global__ void SparseAddKernel(const T *x1_indices, const S *x1_values, const T *x2_indices, const S *x2_values,
                      const T *dense_shape, const K *threshold, T *sum_indices, S *sum_values,
                      const size_t x1_num, const size_t x2_num, bool *valid_indices, const T *whole_index_to_coor) {
  size_t stride = gridDim.x * blockDim.x;
  size_t threadId = blockIdx.x * blockDim.x + threadIdx.x;
  T whole_num = dense_shape[0] * dense_shape[1];
  while (threadId < whole_num) {
    S val;
    InitValue(&val);
    T index = 0;
    for (size_t i = 0; i < x1_num; i++) {
      size_t idx = i * kNumOfColumn;
      if (x1_indices[idx + 1] == threadId) {
        index = x1_indices[idx];
	val = AddImpl(val, x1_values[index]);
      }
    }
    for (size_t i = 0; i < x2_num; i++) {
      size_t idx = i * kNumOfColumn;
      if (x2_indices[idx + 1] == threadId) {
        index = x2_indices[idx];
	val = AddImpl(val, x2_values[index]);
      }
    }
    if (IsInLimit(val, *threshold)) {
      T valid_index = 0;
      for (size_t i = 0; i < x1_num + x2_num; i++) {
        size_t idx = i * kNumOfColumn;
	if (whole_index_to_coor[idx + 1] == threadId) {
          valid_index = whole_index_to_coor[idx];
        }
      }
      valid_indices[valid_index] = true;
      sum_values[valid_index] = val;
      sum_indices[valid_index * kNumOfColumn] = threadId / dense_shape[1];
      sum_indices[valid_index * kNumOfColumn + 1] = threadId % dense_shape[1];
    }
    threadId += stride;
  }
}

template <typename T, typename S, typename K>
CUDA_LIB_EXPORT void SparseAdd(const T *x1_indices, const S *x1_values, const T *x2_indices, const S *x2_values,
                      const T *dense_shape, const K *threshold, T *sum_indices, S *sum_values,
                      const size_t x1_num, const size_t x2_num, bool *valid_indices, const T *whole_index_to_coor,
                      const uint32_t &device_id, cudaStream_t cuda_stream) {
  SparseAddKernel<<<GET_BLOCKS(1), 1, 0, cuda_stream>>>(x1_indices, x1_values, x2_indices, x2_values,
    dense_shape, threshold, sum_indices, sum_values, x1_num, x2_num, valid_indices, whole_index_to_coor);
}

#define GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(index_type, val_type, thr_type)                      \
  template CUDA_LIB_EXPORT void SparseAdd<index_type, val_type, thr_type>(const index_type *x1_indices,   \
    const val_type *x1_values, const index_type *x2_indices, const val_type *x2_values,        \
    const index_type *dense_shape, const thr_type *threshold,                                  \
    index_type *sum_indices, val_type *sum_values, const size_t x1_num, const size_t x2_num,   \
    bool *valid_indices, const index_type *whole_index_to_coor,                                \
    const uint32_t &device_id, cudaStream_t cuda_stream);

GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, int8_t, int8_t)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, int16_t, int16_t)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, int32_t, int32_t)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, int64_t, int64_t)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, float, float)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, double, double)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, cuComplex, float)
GPU_SPARSE_ADD_GRAD_EXPORT_REGISTER(int64_t, cuDoubleComplex, double)
