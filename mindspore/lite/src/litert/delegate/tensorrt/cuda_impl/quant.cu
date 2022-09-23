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

#include "src/litert/delegate/tensorrt/cuda_impl/quant.cuh"
#include <stdio.h>
#include <math.h>
#include "src/litert/delegate/tensorrt/cuda_impl/cuda_helper.h"

__global__ void DeQuantWithPerLayer(const int8_t *input, float *output, int element_cnt, float scale, int zp) {
  // dequnt = (x - zp) * scale
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < element_cnt; pos += blockDim.x * gridDim.x) {
    output[pos] = (input[pos] - zp) * scale;
  }
}

__global__ void DeQuantWithPerChannel(const int8_t *input, float *output, int element_cnt, const float *scale,
                                      const int *zp, size_t stride, size_t bucket_count) {
  // dequnt = (x - zp) * scale
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < element_cnt; pos += blockDim.x * gridDim.x) {
    size_t bucket_index = (pos / stride) % bucket_count;
    output[pos] = (input[pos] - zp[bucket_index]) * scale[bucket_index];
  }
}

void DeQuantWithPerLayer(const int8_t *input, float *output, int element_cnt, float scale, int zp,
                         cudaStream_t stream) {
  auto grid = GET_BLOCKS(element_cnt);
  auto block = GET_THREADS;
  DeQuantWithPerLayer<<<grid, block, 0, stream>>>(input, output, element_cnt, scale, zp);
}

void DeQuantWithPerChannel(const int8_t *input, float *output, int element_cnt, const float *scale, const int *zp,
                           size_t stride, size_t bucket_count, cudaStream_t stream) {
  auto grid = GET_BLOCKS(element_cnt);
  auto block = GET_THREADS;
  DeQuantWithPerChannel<<<grid, block, 0, stream>>>(input, output, element_cnt, scale, zp, stride, bucket_count);
}
