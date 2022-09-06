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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/ragged_tensor_to_sparse_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"
#include <iostream>
#include "mindspore/core/mindapi/base/logging.h" 
template <typename T>
__device__ T array_max(T *array, const size_t len_array){
  for(size_t count =  1; count < len_array; count++){
    if(array[0] < array[count]){
      array[0] = array[count];
    }
  }
  return array[0];
}

template <typename T>
__device__ void cal_sparse_dense_shape(const size_t rank, T **rt_nested_splits, int64_t *sparse_dense_shape,
                                       T *shape_temp, size_t *len_each_row, const size_t value_dim, const size_t* value_shape){
  size_t count = 0, i = 0, j = 0;
  sparse_dense_shape[count++] = len_each_row[0] - 1;
  for(i = 0; i < rank; i++){
    for (j = 0; j < len_each_row[i] - 1; j++){
       shape_temp[j] = rt_nested_splits[i][j + 1] - rt_nested_splits[i][j];
    }
    sparse_dense_shape[count++] = (int64_t)array_max(shape_temp, len_each_row[i] - 1);
  }
  for (i = 1; i < value_dim; i++){
    sparse_dense_shape[count++] = value_shape[i];
  }

}

__device__ void write_part_splits_index(int64_t *input_array, int64_t *out_array, const size_t rank, size_t* static_count, 
                                    const size_t value_dim, const size_t skip_num){
  for (size_t j = 0; j < rank + 1; j++){
    out_array[(rank + value_dim) * (*static_count) + j] = input_array[j];
  }     
  *static_count = *static_count + skip_num;
}

template <typename T>
__device__ void find_index(const size_t x, const size_t rank, T** rt_nested_splits, int64_t *sparse_indices,
                           size_t dim_count, size_t *indices_index, size_t *indices_temp, T *row_count, size_t* static_count, 
                           const size_t value_dim, const size_t skip_num){
  dim_count = dim_count + 1;
  if (dim_count < rank){
      for (indices_index[dim_count] = 0; indices_index[dim_count] < x; indices_index[dim_count]++){
        row_count[dim_count] = rt_nested_splits[dim_count][indices_temp[dim_count] + indices_index[dim_count] + 1]
                               - rt_nested_splits[dim_count][indices_temp[dim_count] + indices_index[dim_count]];
        if (row_count[dim_count] != 0){
          find_index(row_count[dim_count], rank, rt_nested_splits, sparse_indices, dim_count, indices_index, indices_temp, row_count, static_count,
                    value_dim, skip_num);
        }      
      }    
  }    
  if (dim_count == rank){
    for (indices_index[dim_count] = 0; indices_index[dim_count] < x; indices_index[dim_count]++){
      write_part_splits_index((int64_t*)indices_index, sparse_indices, rank, static_count, value_dim, skip_num);
    }         
  }
  indices_temp[dim_count] = indices_temp[dim_count] + x;
}

template <typename S>
__global__ void cal_sparse_values(const S *rt_dense_values, S *sparse_values, const size_t value_num){
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < value_num; idx += blockDim.x * gridDim.x){
    sparse_values[idx] = rt_dense_values[idx];
  }
}

template <typename T, typename S>
__global__ void cal_sparse_indices (T** rt_nested_splits, const S *rt_dense_values,
                                    int64_t *sparse_indices, S *sparse_values, int64_t *sparse_dense_shape,
                                    const size_t rank, size_t *indices_index, size_t *indices_temp, T *row_count,
                                    size_t* static_count, T *shape_temp, size_t *len_each_row, 
                                    const size_t value_num, const size_t value_dim, const size_t* value_shape) {                                           
 
  size_t skip_num = value_num / value_shape[0];
  //sparse_indices cal
  for (indices_index[0] = 0; indices_index[0] < len_each_row[0] - 1; indices_index[0]++){
      row_count[0] = rt_nested_splits[0][indices_index[0] + 1] - rt_nested_splits[0][indices_index[0]];
      if (row_count[0] != 0){
        find_index(row_count[0], rank, rt_nested_splits, sparse_indices, 
                   0, indices_index, indices_temp, row_count, static_count, value_dim, skip_num);
      }
  }
}                                

template <typename T, typename S>
__global__ void check_inputs (T** rt_nested_splits, const S *rt_dense_values,const size_t rank, size_t *len_each_row, const size_t* value_shape, 
                               size_t* error_flag) {                                           
  for (size_t i = 0; i < rank; ++i) {
    if (rt_nested_splits[i][0] != 0) {
      *error_flag = 1;
      return;
      // MS_LOG(EXCEPTION) << "First value of ragged splits must be 0.";
    }
    for (size_t j = 1; j < len_each_row[i]; ++j) {
      if (rt_nested_splits[i][j] < rt_nested_splits[i][j-1]) {
        *error_flag = 2;
        return;
        // MS_LOG(EXCEPTION) << "Ragged splits should be non decreasing, but we got " << rt_nested_splits[i][j - 1]
          // << " followed by " << rt_nested_splits[i][j];
      }
    }
    if (i > 0) {
      size_t last_split =rt_nested_splits[i - 1][len_each_row[i-1] - 1];
      if (len_each_row[i] != last_split + 1) {
        *error_flag = 3;
        return;
        // MS_LOG(EXCEPTION) << "Final value of each ragged split must match the length of the following ragged splits.";
      }
    }
  }
  if (value_shape[0] != rt_nested_splits[rank - 1][len_each_row[rank-1] - 1]) {
    *error_flag = 4;
    return;
    // MS_LOG(EXCEPTION) << "Final value of ragged splits must match the length of the corresponding ragged values.";
  }
} 
template <typename T, typename S>
__global__  void cal_value_and_dense_shape( T** rt_nested_splits, const S *rt_dense_values,
                                           int64_t *sparse_indices, S *sparse_values, int64_t *sparse_dense_shape,
                                           const size_t rank, size_t *indices_index, size_t *indices_temp, T *row_count,
                                           size_t* static_count, T *shape_temp, size_t *len_each_row, 
                                           const size_t value_num, const size_t value_dim, const size_t* value_shape, size_t* error_flag) {
  size_t skip_num = value_num / value_shape[0];
  size_t sum_dim = value_dim + rank;
  size_t temp_1 = 0, temp_2 = skip_num;
    //write whole splits index
  if(value_dim > 1)
  {
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < value_num; idx += blockDim.x * gridDim.x){
      for (size_t j = 0; j < rank + 1; j++){
        sparse_indices[sum_dim * idx + j] = sparse_indices[sum_dim * (idx / skip_num * skip_num) + j];
      }     
    } 
  }
    //write value index
  for(size_t i = 1; i < value_dim; i++){
    temp_1 = value_shape[i];
    temp_2 = temp_2 / value_shape[i];
    for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < value_num; idx += blockDim.x * gridDim.x){
      sparse_indices[sum_dim * idx + rank + i] = idx / temp_2 % temp_1;  
    }    
  } 
  // sparse_dense_shape cal
  cal_sparse_dense_shape(rank, rt_nested_splits, sparse_dense_shape, shape_temp, len_each_row, value_dim, value_shape);
  //sparse_values cal 
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < value_num; idx += blockDim.x * gridDim.x){
    sparse_values[idx] = rt_dense_values[idx];
  }
  // }                                     
}

template <typename T, typename S>
CUDA_LIB_EXPORT void RaggedTensorToSparse( T** rt_nested_splits, const S *rt_dense_values,
                                           int64_t *sparse_indices, S *sparse_values, int64_t *sparse_dense_shape,
                                           const size_t rank, size_t *indices_index, size_t *indices_temp, T *row_count,
                                           size_t* static_count, T *shape_temp, size_t *len_each_row, 
                                           const size_t value_num, const size_t value_dim, const size_t* value_shape, size_t* error_flag, size_t* flag,
                                           const uint32_t &device_id, cudaStream_t cuda_stream) {
  std::cout << "core start"<< std::endl;
  //check inputs
  check_inputs<<<1, 1, 0, cuda_stream>>>(rt_nested_splits, rt_dense_values, rank, len_each_row, value_shape, error_flag); 
  cudaMemcpyAsync(flag, error_flag, sizeof(size_t), cudaMemcpyDeviceToHost, cuda_stream); 
  if(*flag == 0) 
  {
    return;
  }
  //calculate
  cal_sparse_indices<<<1, 1, 0, cuda_stream>>>(rt_nested_splits, rt_dense_values,sparse_indices, sparse_values, sparse_dense_shape,
                                                  rank, indices_index, indices_temp, row_count,static_count, shape_temp, len_each_row, 
                                                  value_num, value_dim, value_shape);
  cal_value_and_dense_shape<<<CUDA_BLOCKS(device_id, value_num), CUDA_THREADS(device_id), 0, cuda_stream>>>
                              (rt_nested_splits, rt_dense_values,sparse_indices, sparse_values, sparse_dense_shape,
                                rank, indices_index, indices_temp, row_count,static_count, shape_temp, len_each_row, 
                                value_num, value_dim, value_shape, error_flag);
}


#define GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(T, S)                      \
  template CUDA_LIB_EXPORT void RaggedTensorToSparse<T, S>(T** rt_nested_splits, const S *rt_dense_values,\
                                           int64_t *sparse_indices, S *sparse_values, int64_t *sparse_dense_shape,\
                                           const size_t rank, size_t *indices_index, size_t *indices_temp, T *row_count,\
                                           size_t* static_count, T *shape_temp, size_t *len_each_row,\
                                           const size_t value_num, const size_t value_dim, const size_t* value_shape, size_t* error_flag, size_t* flag,\
                                           const uint32_t &device_id, cudaStream_t cuda_stream);


GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, bool)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, uint8_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, int8_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, uint16_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, int16_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, int32_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, int64_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, half)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, float)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int32_t, double)

GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, bool)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, uint8_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, int8_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, uint16_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, int16_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, int32_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, int64_t)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, half)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, float)
GPU_RAGGED_TENSOR_TO_SPARSE_GRAD_EXPORT_REGISTER(int64_t, double)
