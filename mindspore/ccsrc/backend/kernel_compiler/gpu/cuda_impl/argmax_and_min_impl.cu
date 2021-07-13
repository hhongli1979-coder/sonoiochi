/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "argmax_and_min_impl.cuh"
#include "runtime/device/gpu/cuda_common.h"
#include "include/cuda_fp16.h"

template <typename T, typename S>
__global__ void ArgMaxAndMin(enum ArgMaxAndMinOpType op, const T *input, const S bound, const size_t outer_size,
                       const size_t inner_size, S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
       pos += gridDim.x * blockDim.x) {
    size_t x = pos / inner_size % outer_size;
    size_t y = pos % inner_size;
    S idx = 0;
    size_t input_offset = x * bound * inner_size + 0 * inner_size + y;
    T max_and_min_data = input[input_offset];
    for (S i = 1; i < bound; i++) {
      input_offset = x * bound * inner_size + i * inner_size + y;
      auto input_data = input[input_offset];
      if (op == ARGMAXANDMIN_TYPE_MAX) {
        idx = input_data > max_and_min_data ? i : idx;
        max_and_min_data = input_data > max_and_min_data ? input_data : max_and_min_data;
      } else {
        idx = input_data < max_and_min_data ? i : idx;
        max_and_min_data = input_data < max_and_min_data ? input_data : max_and_min_data;
      }
    }
    output[pos] = idx;
  }
  return;
}

template <typename T, typename S>
void CalArgMaxAndMin(enum ArgMaxAndMinOpType op, const T *input, const S bound,
                     const size_t outer_size, const size_t inner_size,
                     S *output, cudaStream_t cuda_stream) {
  ArgMaxAndMin<<<GET_BLOCKS(outer_size), GET_THREADS, 0, cuda_stream>>>(op, input, bound, outer_size, inner_size,
                                                                  output);
  return;
}

template void CalArgMaxAndMin<float, int>(enum ArgMaxAndMinOpType op, const float *input, const int bound,
                                          const size_t outer_size, const size_t inner_size,
                                          int *output, cudaStream_t cuda_stream);
template void CalArgMaxAndMin<half, int>(enum ArgMaxAndMinOpType op, const half *input, const int bound,
                                          const size_t outer_size, const size_t inner_size,
                                          int *output, cudaStream_t cuda_stream);
