/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "backend/kernel_compiler/gpu/cuda_impl/list_right_multiply_impl.cuh"

template <typename T>
__global__ void ListRightMultiplyKernel(const T *da, const T *dx, T *db, int num_blocks, int num_dim) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= num_blocks) {
    return;
  }
  const T *ptr_a = da + j * (num_dim * num_dim);
  const T *ptr_x = dx + j * num_dim;
  T *ptr_b = db + j * num_dim;
  for (int k = 0; k < num_dim; ++k) {
    for (int l = 0; l < num_dim; ++l) {
      ptr_b[k] += ptr_a[l] * ptr_x[l];
    }
    ptr_a += num_dim;
  }
}

template <typename T>
void ListRightMultiplyOp(const T *da, const T *dx, T *db, int num_blocks, int num_dim) {
  ListRightMultiplyKernel<<<(num_blocks + 255) / 256, 256>>>(da, dx, db, num_blocks, num_dim);
}

template void ListRightMultiplyOp<float>(const float *da, const float *dx, float *db, int num_blocks, int num_dim);
