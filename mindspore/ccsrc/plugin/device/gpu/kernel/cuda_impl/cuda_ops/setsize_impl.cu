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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/setsize_impl.cuh"
#include <stdio.h>
#include <stdint.h>
#include <include/cuda_runtime.h>
#include <curand_kernel.h>
#include <algorithm>
#include "include/cuda_fp16.h"

__global__ void CalRowsKernel(int64_t *index_val, size_t index_num, size_t index_len, int64_t *dense_stride,
                              int32_t *count) {
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < index_num; idx += gridDim.x * blockDim.x) {
    int32_t cur_id = 0;
    for (size_t j = 0; j < index_len - 1; ++j) {
        cur_id += index_val[idx * index_len + j] * dense_stride[j];
    }
    atomicAdd(&count[cur_id], 1);
  }
}

void CalSetSizeInts(int64_t * indices_t, size_t vals_num, size_t dims, int64_t *kernel_strides,
                    const uint32_t &device_id, cudaStream_t cuda_stream, size_t output_size, int32_t* count) {
  CalRowsKernel<<<CUDA_BLOCKS(device_id, vals_num), CUDA_THREADS(device_id), 0,
                  cuda_stream>>>(indices_t, vals_num, dims, kernel_strides, count);
  return;
}
