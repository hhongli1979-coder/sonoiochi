/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <algorithm>
#include <vector>
#include <iostream>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/roll_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"

template <typename T>
__global__ void Roll(const int64_t nthreads, const int64_t dims, const T* input, T* outputs, const int64_t* dim_size,
                      const int64_t* threshold, const int64_t* dim_range) {
    for (int out_idx = blockIdx.x * blockDim.x + threadIdx.x; out_idx < nthreads; out_idx += gridDim.x * blockDim.x) {
        int64_t offset = 0;
        for (int i = 0; i < dims; i++) {
            const int64_t stride = dim_range[i] / dim_size[i];
            const int64_t shift = dim_size[i] - threshold[i];
            const int64_t indx = (out_idx / stride) % dim_size[i];
            int64_t shifted_indx = (indx + shift) % dim_size[i];
            offset += (shifted_indx - indx) * stride;
        }
        outputs[out_idx+offset] = input[out_idx];
    }
    return;
}

template <typename T>
void CalRoll(const T* input, T* outputs, int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
             const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream) {
    Roll<<<CUDA_BLOCKS(device_id, outer_size), CUDA_THREADS(device_id), 0, cuda_stream>>>
    (outer_size, dims, input, outputs, dim_size, threshold, dim_range);
    return;
}

template CUDA_LIB_EXPORT void CalRoll<int32_t>(const int32_t* input, int32_t* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<float>(const float* input, float* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<half>(const half* input, half* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<double>(const double* input, double* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<int8_t>(const int8_t* input, int8_t* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<uint8_t>(const uint8_t* input, uint8_t* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalRoll<uint32_t>(const uint32_t* input, uint32_t* outputs,
int64_t* dim_size, int64_t* threshold, int64_t* dim_range,
const size_t outer_size, const int64_t dims, const uint32_t &device_id, cudaStream_t cuda_stream);
