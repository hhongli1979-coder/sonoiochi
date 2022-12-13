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

#include "dense_to_dense_set_operation_impl.cuh"
#include <thrust/device_ptr.h>
#include <thrust/set_operations.h>
#include <thrust/execution_policy.h>
#include <thrust/unique.h>
#include <thrust/sort.h>
#include <thrust/for_each.h>
#include <algorithm>
#include <cstdio>


template <typename T>
__global__ void IndicesAndValue(T *y_values_ptr, int64_t *y_indices_ptr, int64_t exist_length,
                                int64_t * group_indices_d, T * intermediate_res, size_t dims_number,
                                size_t length) {
  for (size_t res_i = blockIdx.x * blockDim.x + threadIdx.x; res_i < length; res_i += blockDim.x * gridDim.x) {
    for (size_t i = 0; i < dims_number - 1; i++) {
      y_indices_ptr[(res_i + exist_length) * dims_number + i] = group_indices_d[i];
    }
    y_indices_ptr[(res_i + exist_length) * dims_number + dims_number - 1] = res_i;
    y_values_ptr[res_i + exist_length] = intermediate_res[res_i];
  }
}

__global__ void ShapeOutput(int64_t *y_shape_ptr, size_t *shapes, size_t dims_number, int64_t max_length) {
  for (size_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < dims_number; dim += blockDim.x * gridDim.x) {
    y_shape_ptr[dim] = shapes[dim];
  }
}

__global__ void ShapeOutputLast(int64_t *y_shape_ptr, size_t dims_number, int64_t max_length) {
  y_shape_ptr[dims_number] = max_length;
}

__global__ void GroupIndices(int64_t *group_indices_d, size_t *shapes, size_t dims_number, size_t Quotient) {
  for (int64_t group_indice = (dims_number - 2); group_indice >= 0; group_indice--) {
    group_indices_d[group_indice] = Quotient % shapes[group_indice];
    Quotient = Quotient / shapes[group_indice];
  }
}

template <typename T>
int64_t CalDenseToDenseSetOperation(
  const T *x_1_ptr, const T *x_2_ptr, size_t x_1_size_, size_t x_2_size_,
  int64_t *y_indices_ptr, T *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape, T * intermediate_res,
  size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim, size_t x_2_last_dim,
  size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream) {
  auto policy = thrust::cuda::par.on(cuda_stream);
  int64_t exist_length = 0;
  int64_t max_length = 0;
  thrust::device_ptr<T> res_end;
  // thrust::device_ptr<T> unique_set1_end;
  thrust::device_ptr<T> unique_end;
  int64_t length;
  for (size_t i_group = 0; i_group < groupshape; i_group++) {
    length = 0;
    switch (set_operation) {
      case 0:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim,
                               thrust::device_pointer_cast(intermediate_res));
        break;
      case 1:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim,
                               thrust::device_pointer_cast(intermediate_res));
        break;
      case 2:
        res_end = thrust::set_intersection(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim,
                               thrust::device_pointer_cast(intermediate_res));
        break;
      case 3:
        res_end = thrust::set_union(policy,
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim),
                               thrust::device_pointer_cast(x_2_ptr + i_group * x_2_last_dim) + x_2_last_dim,
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim),
                               thrust::device_pointer_cast(x_1_ptr + i_group * x_1_last_dim) + x_1_last_dim,
                               thrust::device_pointer_cast(intermediate_res));
    }
    thrust::sort(policy, thrust::device_pointer_cast(intermediate_res), res_end);
    unique_end = thrust::unique(policy, thrust::device_pointer_cast(intermediate_res), res_end);
    length = thrust::raw_pointer_cast(unique_end) - intermediate_res;
    if (length > max_length) max_length = length;
    GroupIndices<<<1, 1, 0, cuda_stream>>>(group_indices_d, shapes, dims_number, i_group);
    IndicesAndValue<<<CUDA_BLOCKS(device_id, length), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      y_values_ptr, y_indices_ptr, exist_length, group_indices_d, intermediate_res, dims_number, length);
    exist_length += length;
  }
  ShapeOutput<<<CUDA_BLOCKS(device_id, (dims_number - 1)), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    y_shape_ptr, shapes, (dims_number - 1), max_length);
  ShapeOutputLast<<<1, 1, 0, cuda_stream>>>(
    y_shape_ptr, (dims_number - 1), max_length);
  return exist_length;
}

template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<int8_t>(
  const int8_t *x_1_ptr, const int8_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, int8_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  int8_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<int16_t>(
  const int16_t *x_1_ptr, const int16_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, int16_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  int16_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<int32_t>(
  const int32_t *x_1_ptr, const int32_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, int32_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  int32_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<int64_t>(
  const int64_t *x_1_ptr, const int64_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, int64_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  int64_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<uint8_t>(
  const uint8_t *x_1_ptr, const uint8_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, uint8_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  uint8_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t CalDenseToDenseSetOperation<uint16_t>(
  const uint16_t *x_1_ptr, const uint16_t *x_2_ptr, size_t x_1_size_,
  size_t x_2_size_, int64_t *y_indices_ptr, uint16_t *y_values_ptr, int64_t *y_shape_ptr, size_t groupshape,
  uint16_t * intermediate_res, size_t set_operation, int64_t *group_indices_d, size_t *shapes, size_t x_1_last_dim,
  size_t x_2_last_dim, size_t dims_number, const uint32_t &device_id, cudaStream_t cuda_stream);
