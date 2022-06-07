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

#include "plugin\device\gpu\kernel\cuda_impl\cuda_ops\segment_min_impl.cuh"
#include <limits>
#include "include/cuda_fp16.h"

template <typename T>
__device__ __forceinline__ void max_val_init(T *init_val) {
  *init_val = std::numeric_limits<T>::max();
}
// Handle fp16 differently for assignment
template <>
__device__ __forceinline__ void max_val_init(half *init_val) {
  *init_val = __int2half_rd(65504);  // Max value for Half
}

template <typename T,typename S>
__global__ void SegmentMin(const T *input, const S *segment_ids,
                                   size_t outer_size, size_t inner_size, T init_K, T *output) {
  max_val_init(&init_K);
  for (int t_idx = blockIdx.x * blockDim.x + threadIdx.x; t_idx < KWARPSIZE * inner_size;
       t_idx += blockDim.x * gridDim.x) {
    int segment_id = t_idx / KWARPSIZE / inner_size;
    int inner_id = t_idx / KWARPSIZE % inner_size;
    int lane_id = threadIdx.x % KWARPSIZE;
    T threadK = init_K;

    for (int i = lane_id; i < outer_size; i += KWARPSIZE) {
      if (segment_ids[i] != segment_id) continue;
      T other_K = input[i * inner_size + inner_id];
      if (threadK > other_K) {
        threadK = other_K;
      }
    }
    __syncwarp();
    for (int offset = KWARPSIZE / 2; offset > 0; offset /= 2) {
      T other_K = __shfl_down_sync(0xffffffff, threadK, offset);
      if (threadK > other_K) {
        threadK = other_K;
      }
    }
    __syncwarp();

    if (lane_id == 0) {
      output[segment_id * inner_size + inner_id] = threadK;
    }
    __syncthreads();
  }
}


template <typename T,typename S>
void CalSegmentMin(const T *input, const S *segment_ids, size_t outer_size,
                           size_t inner_size, T *output, cudaStream_t stream) {
  int size = (inner_size * KWARPSIZE);
  T init_K = std::numeric_limits<T>::lowest();  // only init here - overwritten later
  SegmentMin<<<GET_BLOCKS(size), GET_THREADS, 0, stream>>>(input, segment_ids, outer_size,
                                                                   inner_size, init_K, output);
  return;
}


template CUDA_LIB_EXPORT void CalSegmentMin<float,int32_t>(const float *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, float *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<int8_t,int32_t>(const int8_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int8_t *output, cudaStream_t stream);                                                         
template CUDA_LIB_EXPORT void CalSegmentMin<int16_t,int32_t>(const int16_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int16_t *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<int32_t,int32_t>(const int32_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int32_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<int64_t,int32_t>(const int64_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int64_t *output, cudaStream_t stream);                                                                                                                                                                             
template CUDA_LIB_EXPORT void CalSegmentMin<uint8_t,int32_t>(const uint8_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint8_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<uint16_t,int32_t>(const uint16_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint16_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<uint32_t,int32_t>(const uint32_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint32_t *output, cudaStream_t stream);                                                          
template CUDA_LIB_EXPORT void CalSegmentMin<uint64_t,int32_t>(const uint64_t *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint64_t *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<half,int32_t>(const half *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, half *output, cudaStream_t stream);   
template CUDA_LIB_EXPORT void CalSegmentMin<double,int32_t>(const double *input, const int32_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, double *output, cudaStream_t stream);   

template CUDA_LIB_EXPORT void CalSegmentMin<float,int64_t>(const float *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, float *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<int8_t,int64_t>(const int8_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int8_t *output, cudaStream_t stream);                                                         
template CUDA_LIB_EXPORT void CalSegmentMin<int16_t,int64_t>(const int16_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int16_t *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<int32_t,int64_t>(const int32_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int32_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<int64_t,int64_t>(const int64_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, int64_t *output, cudaStream_t stream);                                                                                                                                                                             
template CUDA_LIB_EXPORT void CalSegmentMin<uint8_t,int64_t>(const uint8_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint8_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<uint16_t,int64_t>(const uint16_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint16_t *output, cudaStream_t stream); 
template CUDA_LIB_EXPORT void CalSegmentMin<uint32_t,int64_t>(const uint32_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint32_t *output, cudaStream_t stream);                                                          
template CUDA_LIB_EXPORT void CalSegmentMin<uint64_t,int64_t>(const uint64_t *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, uint64_t *output, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalSegmentMin<half,int64_t>(const half *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, half *output, cudaStream_t stream);         
template CUDA_LIB_EXPORT void CalSegmentMin<double,int64_t>(const double *input, const int64_t *segment_ids,
                                                           size_t outer_size,
                                                           size_t inner_size, double *output, cudaStream_t stream);                                                                                                              

