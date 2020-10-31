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
#include <stdio.h>

#include "dynamic_range_impl.cuh"

#include <cuda_runtime.h>

#include "runtime/device/gpu/cuda_common.h"

template <typename T>
__global__ void DynamicRange(const T *range_start, const T *range_end, const T *range_delta, T *output,
                             int *output_shape, const int max_output_size) {
  T start = range_start[0];
  T end = range_end[0];
  T delta = range_delta[0];

  float range = static_cast<float>(end - start);
  float intermediate_real_output_shape = range / static_cast<float>(delta);
  if (intermediate_real_output_shape < 0 || intermediate_real_output_shape * sizeof(T) > max_output_size) {
    // causes runtime error and exits kernel
    asm("trap;");
  }

  int real_output_shape = static_cast<int>(ceilf(intermediate_real_output_shape));

  if (blockIdx.x * blockDim.x + threadIdx.x == 0) {
    *output_shape = real_output_shape;
  }

  for (size_t gt_id = blockIdx.x * blockDim.x + threadIdx.x; gt_id < real_output_shape; gt_id += blockDim.x * gridDim.x) {
    output[gt_id] = static_cast<T>(static_cast<int>(gt_id)) * delta + start;
  }
}

template <typename T>
void CalDynamicRange(const T *range_start, const T *range_end, const T *range_delta, T *output, int *output_shape,
                     const int max_output_size, cudaStream_t cuda_stream) {
  DynamicRange<<<GET_BLOCKS(max_output_size), GET_THREADS, 0, cuda_stream>>>(range_start, range_end, range_delta,
                                                                             output, output_shape, max_output_size);
}

template void CalDynamicRange<int>(const int *range_start, const int *range_end, const int *range_delta, int *output,
                                   int *output_shape, const int max_output_size, cudaStream_t cuda_stream);

template void CalDynamicRange<half>(const half *range_start, const half *range_end, const half *range_delta, half *output,
                                    int *output_shape, const int max_output_size, cudaStream_t cuda_stream);
