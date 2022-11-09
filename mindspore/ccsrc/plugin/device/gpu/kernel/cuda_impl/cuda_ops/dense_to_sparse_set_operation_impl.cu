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
#include <thrust/adjacent_difference.h>
#include <thrust/copy.h>
#include <thrust/remove.h>
#include <thrust/device_ptr.h>
#include <thrust/set_operations.h>
#include <thrust/execution_policy.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <algorithm>
#include "dense_to_sparse_set_operation_impl.cuh"
#include <cstdio>
#include <thrust/for_each.h>
#include <iostream>
#include <sys/time.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include <iostream>

struct print_functor
{
  __host__ __device__
  void operator()(int val)
  {
      printf("%d ", int(val));
  }
};

template <typename T>
__global__ void IndicesAndValue(T *output_values_ptr, int64_t *output_indices_ptr, int64_t exist_length,
                                int64_t * group_indices_d, T * intermediate_res, size_t dims_number,
                                size_t length) 
{
  for (size_t res_i = blockIdx.x * blockDim.x + threadIdx.x; res_i < length; res_i += blockDim.x * gridDim.x) {
    for (size_t i = 0; i < dims_number - 1; i++) {
      output_indices_ptr[(res_i + exist_length) * dims_number + i] = group_indices_d[i];
    }
    output_indices_ptr[(res_i + exist_length) * dims_number + dims_number - 1] = res_i;
    output_values_ptr[res_i + exist_length] = intermediate_res[res_i];
  }
}

__global__ void ShapeOutput(int64_t *output_shape_ptr, size_t *shapes, size_t dims_number) {
  for (size_t dim = blockIdx.x * blockDim.x + threadIdx.x; dim < dims_number; dim += blockDim.x * gridDim.x) {
    output_shape_ptr[dim] = shapes[dim];
  }
}

__global__ void ShapeOutputLast(int64_t *output_shape_ptr, size_t dims_number, int64_t max_length) {
  output_shape_ptr[dims_number] = max_length;
}

__global__ void GroupIndices(int64_t *group_indices_d, size_t *shapes, size_t dims_number, size_t Quotient) {
  for (int64_t group_indice = (dims_number - 2); group_indice >= 0; group_indice--) {
    group_indices_d[group_indice] = Quotient % shapes[group_indice];
    Quotient = Quotient / shapes[group_indice];
  }
}

__global__ void SparseStrides(int64_t num_element, int64_t* indices_ptr, size_t *group_shape,int64_t* running_group_indices_d, size_t set2_nums, size_t dims_number, size_t* set2_set_sizes_d){
  for (int set2_idx = blockIdx.x * blockDim.x + threadIdx.x; set2_idx < set2_nums; set2_idx+= blockDim.x * gridDim.x){
		  int index = 0;
		  for (size_t indices_idx = 0; indices_idx < dims_number - 1; indices_idx++){
			  int intermediate = indices_ptr[set2_idx * (dims_number)+indices_idx];
			  for (size_t k = indices_idx + 1; k < dims_number - 1; k++)
			  {intermediate *= group_shape[k];}
			  index += intermediate;
		  }
      MsAtomicAdd(set2_set_sizes_d + index,size_t(1));
	  }
}

template <typename T>
void CalSparseStride(int64_t num_elements, T* b_indices_ptr, size_t *group_shape_d,int64_t* running_group_indices_d, size_t set2_nums, size_t dims_number,
                     size_t* set2_set_sizes_d,const uint32_t &device_id, cudaStream_t cuda_stream)
{ 
  cudaEvent_t start, stop;
  float elapsedTime = 0.0;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start, 0);
  SparseStrides<<<CUDA_BLOCKS(device_id, (set2_nums)), CUDA_THREADS(device_id), 0, cuda_stream>>>(num_elements, b_indices_ptr, group_shape_d, running_group_indices_d, 
                                          set2_nums, dims_number, set2_set_sizes_d);
  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsedTime, start, stop);
  std::cout <<"SparseStrides time is"<< elapsedTime << std::endl;
  cudaEventDestroy(start);
  cudaEventDestroy(stop);                                                                               
}

template <typename T>
int64_t DenseToSparseSetOperation(T *a_ptr, T *b_values_ptr, T* a_work_d,T* b_values_work_d, 
                                  size_t a_size_, size_t b_values_size_,size_t set_operation,
                                  size_t* set2_set_sizes_h,int64_t num_elements, int64_t a_last_dim,size_t dims_number, 
                                  T* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                  int64_t* output_indices_ptr, T* output_values_ptr, int64_t* output_shape_ptr,
                                  const uint32_t &device_id, cudaStream_t cuda_stream)
{ cudaEvent_t start, stop;
  float elapsedTime = 0.0;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start, 0);
  auto policy = thrust::cuda::par.on(cuda_stream);
  cudaMemcpyAsync(a_work_d, a_ptr, a_size_ * sizeof(T), cudaMemcpyDeviceToDevice, cuda_stream);
  cudaMemcpyAsync(b_values_work_d, b_values_ptr, b_values_size_ * sizeof(T), cudaMemcpyDeviceToDevice, cuda_stream);
  int64_t exist_length = 0;
  int64_t max_length = 0;
  thrust::device_ptr<T> res_end;
  thrust::device_ptr<T> unique_set1_end;
  thrust::device_ptr<T> unique_set2_end;
  int64_t length;
  size_t set_1_length;
  size_t set_2_length;  
  size_t set2_start = 0;
  for (int64_t flat_group_index = 0; flat_group_index < num_elements; flat_group_index++)
  {
    length = 0; 
    thrust::sort(policy,
                 thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                 thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + a_last_dim);
    thrust::sort(policy,
                 thrust::device_pointer_cast(b_values_work_d + set2_start),
                 thrust::device_pointer_cast(b_values_work_d + set2_start) + set2_set_sizes_h[flat_group_index]);          
    unique_set1_end = thrust::unique(policy,
                 thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                 thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + a_last_dim);
    set_1_length = unique_set1_end - thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim);
    unique_set2_end = thrust::unique(policy,
                 thrust::device_pointer_cast(b_values_work_d + set2_start),
                 thrust::device_pointer_cast(b_values_work_d + set2_start) + set2_set_sizes_h[flat_group_index]);
    set_2_length = unique_set2_end - thrust::device_pointer_cast(b_values_work_d + set2_start); 
    switch(set_operation)
    {
      case 0:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + set_1_length,
                               thrust::device_pointer_cast(b_values_work_d + set2_start),
                               thrust::device_pointer_cast(b_values_work_d + set2_start) + set_2_length,
                               thrust::device_pointer_cast(intermediate_res_ptr));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res_ptr;
        break;
      case 1:
        res_end = thrust::set_difference(policy,
                               thrust::device_pointer_cast(b_values_work_d + set2_start),
                               thrust::device_pointer_cast(b_values_work_d + set2_start) + set_2_length,
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res_ptr));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res_ptr;
        break;
      case 2:
        res_end = thrust::set_intersection(policy,
                               thrust::device_pointer_cast(b_values_work_d + set2_start),
                               thrust::device_pointer_cast(b_values_work_d + set2_start) + set_2_length,
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res_ptr));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res_ptr;
        break;
      case 3:
        res_end = thrust::set_union(policy,
                               thrust::device_pointer_cast(b_values_work_d + set2_start),
                               thrust::device_pointer_cast(b_values_work_d + set2_start) + set_2_length,
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim),
                               thrust::device_pointer_cast(a_work_d + flat_group_index * a_last_dim) + set_1_length,
                               thrust::device_pointer_cast(intermediate_res_ptr));
        length = thrust::raw_pointer_cast(res_end) - intermediate_res_ptr;
        break;         
    }  
    if (length > max_length) max_length = length;
    set2_start += set2_set_sizes_h[flat_group_index];
    GroupIndices<<<1, 1, 0, cuda_stream>>>(group_indices_d, shapes, dims_number, flat_group_index);
    IndicesAndValue<<<CUDA_BLOCKS(device_id, length), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      output_values_ptr, output_indices_ptr, exist_length, group_indices_d, intermediate_res_ptr, dims_number, length);
    exist_length += length;
  }
  ShapeOutput<<<CUDA_BLOCKS(device_id, (dims_number - 1)), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      output_shape_ptr, shapes, (dims_number - 1));
  ShapeOutputLast<<<1, 1, 0, cuda_stream>>>(
      output_shape_ptr, (dims_number - 1), max_length);   
  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsedTime, start, stop);
  std::cout <<"DenseToSparseSetOperation is "<< elapsedTime << std::endl;
  cudaEventDestroy(start);
  cudaEventDestroy(stop);     
  return exist_length;
}

template CUDA_LIB_EXPORT void CalSparseStride<int64_t>(int64_t num_elements, int64_t* b_indices_ptr, size_t *group_shape_d,int64_t* running_group_indices_d, size_t set2_nums, size_t dims_number,
                                                       size_t* set2_set_sizes_d, const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<int8_t>(int8_t *a_ptr, int8_t *b_values_ptr, int8_t* a_work_d,int8_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_,
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, int8_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, int8_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<int16_t>(int16_t *a_ptr, int16_t *b_values_ptr, int16_t* a_work_d,int16_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_,
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, int16_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, int16_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<int32_t>(int32_t *a_ptr, int32_t *b_values_ptr, int32_t* a_work_d,int32_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_,
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, int32_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, int32_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<int64_t>(int64_t *a_ptr, int64_t *b_values_ptr, int64_t* a_work_d,int64_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_, 
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, int64_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, int64_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<uint8_t>(uint8_t *a_ptr, uint8_t *b_values_ptr, uint8_t* a_work_d,uint8_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_, 
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, uint8_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, uint8_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT int64_t DenseToSparseSetOperation<uint16_t>(uint16_t *a_ptr, uint16_t *b_values_ptr,uint16_t* a_work_d,uint16_t* b_values_work_d, 
                                                size_t a_size_, size_t b_values_size_, 
                                                size_t set_operation, size_t* set2_set_sizes_h, int64_t num_elements, int64_t a_last_dim,
                                                size_t dims_number, uint16_t* intermediate_res_ptr, int64_t* group_indices_d,size_t* shapes,
                                                int64_t* output_indices_ptr, uint16_t* output_values_ptr, int64_t* output_shape_ptr,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);

