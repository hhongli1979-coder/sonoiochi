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

#include "unravel_index_impl.cuh"

template <typename T>
__global__ void UnravelIndex(const T *input, const size_t outer_size, const size_t inner_size, T *output) {
  
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
       pos += gridDim.x * blockDim.x) {
    output[pos] = 1;
  }
  return;
}

template <typename T>
void CalUnravelIndex(const T *input, const size_t outer_size, const size_t inner_size, T *output,
               const uint32_t &device_id, cudaStream_t cuda_stream) {
  
    UnravelIndex<<<CUDA_BLOCKS(device_id, outer_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(input, outer_size,
                                                                                          inner_size, output);

  return;
}

template CUDA_LIB_EXPORT void CalUnravelIndex<int32_t>(const int32_t *input, const size_t outer_size,
                                                    const size_t inner_size, int32_t *output, const uint32_t &device_id,
                                                    cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalUnravelIndex<int64_t>(const int64_t *input, const size_t outer_size,
                                                    const size_t inner_size, int64_t *output, const uint32_t &device_id,
                                                    cudaStream_t cuda_stream);
