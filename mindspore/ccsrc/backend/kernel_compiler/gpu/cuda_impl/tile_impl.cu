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

#include "backend/kernel_compiler/gpu/cuda_impl/tile_impl.cuh"

template <typename T>
__global__ void TileKernel(const size_t elem_num, const size_t dims, const size_t *input_dims,
                           const size_t *input_block, const size_t *output_dims, const size_t *output_block,
                           const T *input_addr, T *output_addr) {
  for (size_t output_idx = blockIdx.x * blockDim.x + threadIdx.x; output_idx < elem_num;
       output_idx += blockDim.x * gridDim.x) {
    size_t input_idx = 0;
    for (size_t i = 0; i < dims; i++) {
      input_idx += output_idx / output_block[i] % output_dims[i] % input_dims[i] * input_block[i];
    }
    output_addr[output_idx] = input_addr[input_idx];
  }
  return;
}

template <typename T>
void Tile(const size_t &elem_num, const size_t &dims, const size_t *input_dims, const size_t *input_block,
          const size_t *output_dims, const size_t *output_block, const T *input_addr, T *output_addr,
          cudaStream_t stream) {
  TileKernel<<<GET_BLOCKS(elem_num), GET_THREADS, 0, stream>>>(elem_num, dims, input_dims, input_block, output_dims,
                                                               output_block, input_addr, output_addr);
}

template void Tile(const size_t &elem_num, const size_t &dims, const size_t *input_dims, const size_t *input_block,
                   const size_t *output_dims, const size_t *output_block, const float *input_addr, float *output_addr,
                   cudaStream_t stream);
template void Tile(const size_t &elem_num, const size_t &dims, const size_t *input_dims, const size_t *input_block,
                   const size_t *output_dims, const size_t *output_block, const half *input_addr, half *output_addr,
                   cudaStream_t stream);
template void Tile(const size_t &elem_num, const size_t &dims, const size_t *input_dims, const size_t *input_block,
                   const size_t *output_dims, const size_t *output_block, const int *input_addr, int *output_addr,
                   cudaStream_t stream);
