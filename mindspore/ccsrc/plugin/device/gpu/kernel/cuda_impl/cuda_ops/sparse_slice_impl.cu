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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_slice_impl.cuh"
#include <algorithm>
#include "plugin/device/cpu/kernel/nnacl/op_base.h"


template <typename DataType, typename IndexType>

__global__ void SparseSliceKernel(const IndexType *indices_ptr, const DataType *values_ptr,
                                        const IndexType *x_ptr, IndexType *start_ptr, IndexType *size_ptr,
                                         IndexType *y_indices_ptr, DataType *y_values_ptr, IndexType *out_shape_ptr,
                                          size_t input_nnz_, size_t num_dim_, uint32_t device_id,
                                           cudaStream_t cuda_stream) {
  T non_zeros = 0;
  out_shape_ptr = size_ptr;
  for (size_t input_nz = blockIdx.x * blockDim.x + threadIdx.x; input_nz <= input_nnz_; input_nz += blockDim.x * gridDim.x) {
    size_t select = 1;
    size_t value = values_ptr[input_nz];
    for (dim = 0; dim <= num_dim_; dim += 1) {
      T start = start_ptr[dim];
      T end = size_ptr[dim] + start;
      T index = indices_ptr[input_nz][dim];
      if (index < start || index > end) {
        select = 0;
      }
    if {select} {
      y_values_ptr[non_zeros] = value
      for (dim = 0; dim <= num_dim_; dim += 1) {
        T start = start_ptr[dim];
        T end = size_ptr[dim] + start;
        T index = indices_ptr[input_nz][dim];
        T new_index = index - start;
        y_indices_ptr[non_zeros][dim] = new_index;
        non_zeros += 1;
        }
      }
    }
  }
}

template <typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SparseSlice(const IndexType *indices_ptr, const DataType *values_ptr,
                                     const IndexType *x_ptr, IndexType *start_ptr, IndexType *size_ptr,
                                     IndexType *y_indices_ptr, DataType *y_values_ptr, IndexType *out_shape_ptr,
                                     size_t input_nnz_, size_t num_dim_, uint32_t device_id, cudaStream_t cuda_stream) {
  int threads_per_block = CUDA_THREADS(device_id);
  unsigned int grid_num = UP_DIV(input_nnz_ + 1, threads_per_block);
  SparseSliceKernel<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    x_ptr, indices_ptr, start_ptr, new_indices_ptr, y_ptr, input_nnz_, output_nnz_, num_dim_);
}

template CUDA_LIB_EXPORT void SparseSlice<int64_t, int64_t>(const 64 *indices_ptr, const int64_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           int64_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<int32_t, int64_t>(const 64 *indices_ptr, const int32_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           int32_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<int16_t, int64_t>(const 64 *indices_ptr, const int16_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           int16_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<int8_t, int64_t>(const 64 *indices_ptr, const int8_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           int8_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<uint16_t, int64_t>(const 64 *indices_ptr, const uint16_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           uint16_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<uint8_t, int64_t>(const 64 *indices_ptr, const uint8_t *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           uint8_t *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<float, int64_t>(const 64 *indices_ptr, const float32 *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           float32 *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<half, int64_t>(const 64 *indices_ptr, const float16 *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           float16 *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseSlice<double, int64_t>(const 64 *indices_ptr, const float64 *values_ptr,
                                                           const int64_t *x_ptr, const int64_t *start_ptr,
                                                           const int64_t *size_ptr, int64_t *y_indices_ptr,
                                                           float64 *y_values_ptr, int64_t *out_shape_ptr,
                                                           size_t input_nnz_, size_t num_dim_,
                                                           uint32_t device_id, cudaStream_t cuda_stream);
