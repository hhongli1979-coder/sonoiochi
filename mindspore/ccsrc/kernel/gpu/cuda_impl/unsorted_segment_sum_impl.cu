/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "unsorted_segment_sum_impl.cuh"
#include "device/gpu/cuda_common.h"
#include <iostream>

template <typename T>
__global__ void FillDeviceArray(T* addr, const size_t len, const float value) {
    T value_ = static_cast<T> (value);
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x){
        addr[i] = value_;
    }
    return;
}
template <typename T>
__global__ void UnsortedSegmentSumKernel(const int input_total_size, T *data, const int *segment_ids,
                                         const int input_outer_dims_size, const int output_outer_dims_size, T *output) {
  int inner_dims_size = input_total_size / input_outer_dims_size;
  int input_segment_index;
  int segment_offset;
  int output_segment_index;
  int output_index;
  for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < input_total_size; i += blockDim.x * gridDim.x){
    input_segment_index = i / inner_dims_size;
    segment_offset = i % inner_dims_size;
    output_segment_index = segment_ids[input_segment_index];
    if(output_segment_index < 0 || output_segment_index >= output_outer_dims_size) {
      continue;
    }
    output_index = output_segment_index * inner_dims_size + segment_offset;
    atomicAdd(output + output_index, data[i]);
  }
  return;
}

template<typename T>
void FillDeviceArray(const size_t input_size, T* addr, const float value,  cudaStream_t cuda_stream) {
    FillArray<<<GET_BLOCKS(input_size), GET_THREADS, 0, cuda_stream>>>(addr, input_size, value);
    return;  
}

template <typename T>
void CalUnsortedSegmentSum(const int size, T *data, const int *segment_ids, const int input_outer_dims_size,
                           const int output_outer_dims_size, T *output, cudaStream_t cuda_stream) {
  UnsortedSegmentSumKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, data, segment_ids, input_outer_dims_size, output_outer_dims_size, output);
  return;
}


template void CalUnsortedSegmentSum<int>(const int size, int *data, const int *segment_ids, const int input_outer_dims_size,
                                         const int output_outer_dims_size, int *output, cudaStream_t cuda_stream);
template void CalUnsortedSegmentSum<float>(const int size, float *data, const int *segment_ids, const int input_outer_dims_size,
                                           const int output_outer_dims_size, float *output, cudaStream_t cuda_stream);
