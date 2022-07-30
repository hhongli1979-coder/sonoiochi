/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_tensor_dense_add_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
__global__ void SparseTensorDenseAddKernel(size_t ndims, size_t *x1_indices_addr, T *x1_values_addr,
                                           size_t *x1_shape_addr, T *x2_values_addr, T *y_addr) {
  size_t num_nnz = ndims;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (num_nnz); pos += blockDim.x * gridDim.x) {
    size_t index = pos;
    size_t unraveled_index = 1;
    for (size_t d=0; d<ndims; ++d){
      index += unraveled_index * x1_indices_addr[pos*ndims+d];
      unraveled_index *= x1_shape_addr[ndims-1-d];
    }
    y_addr[index] += x1_values_addr[pos];
  }
}

template <typename T>
void SparseTensorDenseAddKernel(size_t ndims, size_t *x1_indices_addr, T *x1_values_addr, size_t *x1_shape_addr,
                                T *x2_values_addr, T *y_addr, cudaStream_t cuda_stream) {
  SparseTensorDenseAddKernel<<<GET_BLOCKS(ndims), GET_THREADS, 0, cuda_stream>>>(ndims, x1_indices_addr, x1_values_addr,
                                                                                x1_shape_addr, x2_values_addr, y_addr);
}

template CUDA_LIB_EXPORT void SparseTensorDenseAddKernel(size_t size, size_t *x1_indices_addr, float *x1_values_addr,
                                                         size_t *x1_shape_addr, float *x2_values_addr, float *y_addr,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void SparseTensorDenseAddKernel(size_t size, size_t *x1_indices_addr, half *x1_values_addr,
                                                         size_t *x1_shape_addr, half *x2_values_addr, half *y_addr,
                                                         cudaStream_t cuda_stream);
