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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/nan_to_num_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T>
__global__ void CalNanToNumKernel(int size, T *input_addr, T *output_addr,
                                  T nan_value, T posinf_value, T neginf_value) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    if (isinf(input_addr[pos]) != 0) {
      output_addr[pos] = input_addr[pos] > static_cast<T>(0) ? posinf_value : neginf_value;
    } else if (isnan(input_addr[pos])) {
      output_addr[pos] = nan_value;
    } else {
      output_addr[pos] = input_addr[pos];
    }
  }
}

__global__ void CalNanToNumKernel(int size, half *input_addr, half *output_addr,
                                  half nan_value, half posinf_value, half neginf_value) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    if (__hisinf(input_addr[pos]) != 0) {
      output_addr[pos] = input_addr[pos] > static_cast<half>(0) ? posinf_value : neginf_value;
    } else if (__hisnan(input_addr[pos])) {
      output_addr[pos] = nan_value;
    } else {
      output_addr[pos] = input_addr[pos];
    }
  }
}

template <typename T>
void CalNanToNum(int size, T *input_addr, T *output_addr,
                 T nan_value, T posinf_value, T neginf_value, cudaStream_t cuda_stream) {
  CalNanToNumKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(size, input_addr, output_addr,
                                                                       nan_value, posinf_value, neginf_value);
}

template CUDA_LIB_EXPORT void CalNanToNum(int size, float *input_addr, float *output_addr, float nan_value,
                                          float posinf_value, float neginf_value, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalNanToNum(int size, half *input_addr, half *output_addr, half nan_value,
                                          half posinf_value, half neginf_value, cudaStream_t cuda_stream);
