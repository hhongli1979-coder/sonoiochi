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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/nth_element_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/topk_impl.cu"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/topk_lib.cuh"
#include <limits>
#include <algorithm>
#include "include/cuda_fp16.h"
#include <stdio.h>  

// #define TOPK_HELPER(BLOCK, NUM_WARP_Q, NUM_THREAD_Q, IS_DESCEND)                                                   \
//   do {                                                                                                             \
//     TopKBlock<T, S, NUM_WARP_Q, NUM_THREAD_Q, BLOCK, IS_DESCEND>                                                   \
//       <<<block_num_limit, BLOCK, 0, stream>>>(outer_size, inner_size, input, output, output_index, k_cut, init_K); \
//   } while (0)


template <typename T,typename S>
void NthElement(const int outer_size, const int inner_size, const T *input, S k_cut, T *output, S *output_index,
              const T init_K, cudaStream_t stream) {
  int block_num_limit = outer_size < 128 ? outer_size : 128;
  if (k_cut > inner_size) k_cut = inner_size;
  printf("here is nth.cu");
  if (k_cut <= 32) {
    // num-threads-of-block, warp-queue-size, thread-queue-size
    TOPK_HELPER(256, 32, 2, true);
  } else if (k_cut <= 64) {
    TOPK_HELPER(256, 64, 3, true);
  } else if (k_cut <= 128) {
    TOPK_HELPER(256, 128, 3, true);
  } else {
    TOPK_HELPER(1024, 128, 3, true);
  }
}

template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const half *input, int k_cut,
                                       half *output, int *output_index, const half init_K, cudaStream_t stream);
template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const float *input, int k_cut,
                                       float *output, int *output_index, const float init_K, cudaStream_t stream);
template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const int8_t *input, int k_cut,
                                       int8_t *output, int *output_index, const int8_t init_K, cudaStream_t stream);
template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const uint16_t *input, int k_cut,
                                       uint16_t *output, int *output_index, const uint16_t init_K, cudaStream_t stream);

template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const int16_t *input, int k_cut,
                                       int16_t *output, int *output_index, const int16_t init_K, cudaStream_t stream);
template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const uint8_t *input, int k_cut,
                                       uint8_t *output, int *output_index, const uint8_t init_K, cudaStream_t stream);

template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const int32_t *input, int k_cut,
                                       int32_t *output, int *output_index, const int32_t init_K, cudaStream_t stream);

template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const int64_t *input, int k_cut,
                                       int64_t *output, int *output_index, const int64_t init_K, cudaStream_t stream);
template CUDA_LIB_EXPORT void NthElement(const int outer_size, const int inner_size, const double *input, int k_cut,
                                       double *output, int *output_index, const double init_K, cudaStream_t stream);