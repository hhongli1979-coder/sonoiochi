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
#include <cuda_runtime.h>

#include "sequence_mask_impl.cuh"
#include "runtime/device/gpu/cuda_common.h"

__global__ void ValidateArgs(int *maxlen, const int lengths_size, const int max_output_size) {
  int maxlen_value = *maxlen;
  if (maxlen_value < 0 || lengths_size * maxlen_value > max_output_size) {
    asm("trap;");
  }
}

template <typename T, typename S>
__global__ void SequenceMask(
    const T *input, const int lengths_size, int *maxlen, S *output, size_t *output_shape, const int max_output_size) {
  int maxlen_value = *maxlen;
  
  if (blockIdx.x * blockDim.x + threadIdx.x == 0) {
    *output_shape = maxlen_value;
  }
  
  size_t output_size = lengths_size * maxlen_value;

  for (size_t gt_id = blockIdx.x * blockDim.x + threadIdx.x; gt_id < output_size; gt_id += gridDim.x * blockDim.x) {
    float mask_comparison_value = gt_id % maxlen_value;
    int input_comparison_index = (gt_id - mask_comparison_value) / maxlen_value;
    bool result = mask_comparison_value < static_cast<float>(input[input_comparison_index]);
    output[gt_id] = static_cast<S>(result);
  }
}

template <typename T, typename S>
void CalSequenceMask(const T *lengths, const int lengths_size, int *maxlen, S *output, size_t *output_shape,
                     const int max_output_size, cudaStream_t cuda_stream) {
  ValidateArgs<<<1, 1, 0, cuda_stream>>>(maxlen, lengths_size, max_output_size);
  SequenceMask<<<GET_BLOCKS(max_output_size), GET_THREADS, 0, cuda_stream>>>(lengths, lengths_size, maxlen, output,
                                                                             output_shape, max_output_size);
}

template void CalSequenceMask<int, bool>(const int *lengths, const int lengths_size, int *maxlen, bool *output,
                                         size_t *output_shape, const int max_output_size, cudaStream_t cuda_stream);

template void CalSequenceMask<half, bool>(const half *lengths, const int lengths_size, int *maxlen, bool *output,
                                          size_t *output_shape, const int max_output_size, cudaStream_t cuda_stream);
