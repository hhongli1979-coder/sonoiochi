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

#include <limits>
#include <stdint.h>
#include <algorithm>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_matrix_softmax_impl.cuh"
#include "include/cuda_fp16.h"
#include "plugin/device/cpu/kernel/nnacl/op_base.h"

template<typename DataType, typename IndexType>
__global__ void SparseMatrixSoftmaxKernel(const int rows, const IndexType *indptr, const DataType *values, DataType *softmax) {
  for (size_t id = blockIdx.x * blockDim.x + threadIdx.x; id < rows; id += blockDim.x * gridDim.x) {
    const IndexType begin = indptr[id];
    const IndexType end = indptr[id+1];

    DataType row_max = std::numeric_limits<int>::min();
    for (int r_i = begin; r_i < end; ++r_i) {
      row_max = max(row_max, values[r_i]);
    }
    DataType sum_exp = 0;
    for (int r_i = begin; r_i < end; ++r_i) {
      const DataType exp_i = exp(values[r_i] - row_max);
      softmax[r_i] = exp_i;
      sum_exp += exp_i;
    }
    for (int r_i = begin; r_i < end; ++r_i) {
      softmax[r_i] = softmax[r_i] / sum_exp;
    }
  }
}

template<typename IndexType>
__global__ void GpuCopy(const IndexType *origin, IndexType *destination, const int N) {
  for (size_t id = blockIdx.x * blockDim.x + threadIdx.x; id < N; id += blockDim.x * gridDim.x) {
    destination[id] = origin[id];
  }
}

template<typename DataType, typename IndexType>
CUDA_LIB_EXPORT void SparseMatrixSoftmax(const int shape_size, const int batch_pointers_size, const int row_pointers_size, const int col_indices_size, 
                                         const IndexType *x_dense_shape, const IndexType *x_batch_pointers, 
                                         const IndexType *x_row_pointers, const IndexType *x_col_indices, const DataType *x_values, 
                                         IndexType *y_dense_shape, IndexType *y_batch_pointers, IndexType *y_row_pointers,
                                         IndexType *y_col_indices, DataType *softmax, 
                                         uint32_t device_id, cudaStream_t cuda_stream) {

  int threads_per_block = CUDA_THREADS(device_id);
  unsigned int grid_num = UP_DIV(row_pointers_size - 1, threads_per_block);

  // Copy identical Tensors
  GpuCopy<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    x_dense_shape, y_dense_shape, shape_size
  );
  GpuCopy<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    x_batch_pointers, y_batch_pointers, batch_pointers_size
  );
  GpuCopy<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    x_row_pointers, y_row_pointers, row_pointers_size
  );
  GpuCopy<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    x_col_indices, y_col_indices, col_indices_size
  );

  // Compute sparse matrix softmax
  SparseMatrixSoftmaxKernel<<<grid_num, threads_per_block, 0, cuda_stream>>>(
    row_pointers_size, x_row_pointers, x_values, softmax
  );

}

template CUDA_LIB_EXPORT void SparseMatrixSoftmax<float, int32_t>(const int shape_size, const int batch_pointers_size, const int row_pointers_size, const int col_indices_size,
                                                                  const int32_t *x_dense_shape, const int32_t *x_batch_pointers, 
                                                                  const int32_t *x_row_pointers, const int32_t *x_col_indices, const float *x_values, 
                                                                  int32_t *y_dense_shape, int32_t *y_batch_pointers, int32_t *y_row_pointers,
                                                                  int32_t *y_col_indices, float *softmax, 
                                                                  uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseMatrixSoftmax<float, int64_t>(const int shape_size, const int batch_pointers_size, const int row_pointers_size, const int col_indices_size,
                                                                  const int64_t *x_dense_shape, const int64_t *x_batch_pointers, 
                                                                  const int64_t *x_row_pointers, const int64_t *x_col_indices, const float *x_values, 
                                                                  int64_t *y_dense_shape, int64_t *y_batch_pointers, int64_t *y_row_pointers,
                                                                  int64_t *y_col_indices, float *softmax, 
                                                                  uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseMatrixSoftmax<double, int32_t>(const int shape_size, const int batch_pointers_size, const int row_pointers_size, const int col_indices_size,
                                                                   const int32_t *x_dense_shape, const int32_t *x_batch_pointers, 
                                                                   const int32_t *x_row_pointers, const int32_t *x_col_indices, const double *x_values, 
                                                                   int32_t *y_dense_shape, int32_t *y_batch_pointers, int32_t *y_row_pointers,
                                                                   int32_t *y_col_indices, double *softmax, 
                                                                  uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseMatrixSoftmax<double, int64_t>(const int shape_size, const int batch_pointers_size, const int row_pointers_size, const int col_indices_size,
                                                                   const int64_t *x_dense_shape, const int64_t *x_batch_pointers, 
                                                                   const int64_t *x_row_pointers, const int64_t *x_col_indices, const double *x_values, 
                                                                   int64_t *y_dense_shape, int64_t *y_batch_pointers, int64_t *y_row_pointers,
                                                                   int64_t *y_col_indices, double *softmax, 
                                                                   uint32_t device_id, cudaStream_t cuda_stream);

