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
#include "dynamic_range_impl.cuh"

#include <cuda_runtime.h>
#include <stdio.h>

#include <cstdint>

#include "runtime/device/gpu/cuda_common.h"

template <typename T>
__global__ void DynamicRange(const T *range_start, const T *range_delta, T *output,
                             const size_t output_size) {
  T start = range_start[0];
  T delta = range_delta[0];

  for (size_t gt_id = blockIdx.x * blockDim.x + threadIdx.x; gt_id < output_size; gt_id += blockDim.x * gridDim.x) {
    output[gt_id] = static_cast<T>(static_cast<int>(gt_id)) * delta + start;
  }
}

template <typename T>
void CalDynamicRange(const T *range_start, const T *range_delta, T *output,
                     const size_t output_size, cudaStream_t cuda_stream) {
  DynamicRange<<<GET_BLOCKS(output_size), GET_THREADS, 0, cuda_stream>>>(range_start, range_delta,
                                                                             output, output_size);
}

template void CalDynamicRange<int>(const int *range_start, const int *range_delta,
                                   int *output, const size_t output_size, cudaStream_t cuda_stream);

template void CalDynamicRange<int64_t>(const int64_t *range_start, const int64_t *range_delta,
                                        int64_t *output, const size_t output_size, cudaStream_t cuda_stream);

template void CalDynamicRange<float>(const float *range_start, const float *range_delta,
                                     float *output, const size_t output_size, cudaStream_t cuda_stream);

