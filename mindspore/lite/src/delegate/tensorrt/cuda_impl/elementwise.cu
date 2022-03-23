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

#include "src/delegate/tensorrt/cuda_impl/elementwise.cuh"
#include <stdio.h>
#include "src/delegate/tensorrt/cuda_impl/cuda_helper.h"

template <typename T, typename S, typename R>
__global__ void MulKernel(const T *input1, const S *input2, R *output, size_t element_cnt) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < element_cnt; pos += blockDim.x * gridDim.x) {
    output[pos] = input1[pos] * input2[pos];
  }
}

template <typename T, typename S, typename R>
__global__ void BroadcastMulKernel(const T *input1, const S *input2, R *output, size_t dims_before_axis,
                                   size_t dims_at_axis, size_t dims_after_axis) {
  size_t element_cnt = dims_before_axis * dims_at_axis * dims_after_axis;
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < element_cnt; pos += blockDim.x * gridDim.x) {
    size_t pos_broadcast = dims_after_axis * pos / (dims_at_axis * dims_after_axis) + pos % dims_after_axis;
    output[pos] = input1[pos] * input2[pos_broadcast];
  }
}

template <typename T, typename S, typename R>
void Mul(const T *input1, const S *input2, R *output, size_t element_cnt, cudaStream_t stream) {
  MulKernel<<<GET_BLOCKS(element_cnt), GET_THREADS, 0, stream>>>(input1, input2, output, element_cnt);
}

template <typename T, typename S, typename R>
void BroadcastMul(const T *input1, const S *input2, R *output, size_t dims_before_axis, size_t dims_at_axis,
                  size_t dims_after_axis, cudaStream_t stream) {
  size_t element_cnt = dims_before_axis * dims_at_axis * dims_after_axis;
  BroadcastMulKernel<<<GET_BLOCKS(element_cnt), GET_THREADS, 0, stream>>>(input1, input2, output, dims_before_axis,
                                                                          dims_at_axis, dims_after_axis);
}

template void Mul(const float *input1, const float *input2, float *output, size_t element_cnt, cudaStream_t stream);

template void BroadcastMul(const float *input1, const float *input2, float *output, size_t dims_before_axis,
                           size_t dims_at_axis, size_t dims_after_axis, cudaStream_t stream);
