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

#include "backend/kernel_compiler/gpu/cuda_impl/jacobi_block_jtj_impl.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/util.cuh"

template <typename T>
__global__ void JacobiBlockJtJKernel(const T *dj, const int *d_indices, T *d_jtj, int num_dim_j,
                                     int num_residual, int num_dim_p, int indices_dim) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= num_residual) {
    return;
  }

  for (int dim = 0; dim < indices_dim; ++dim) {
    int id = d_indices[r * indices_dim + dim];
    T *ptr_jtj = d_jtj + id * num_dim_p * num_dim_p;
    for (int k = 0; k < num_dim_p; ++k) {
      for (int l = 0; l < num_dim_p; ++l) {
        T buf = 0;
        for (int j = 0; j < num_dim_j; ++j) {
          const T *ptr_j_start = dj + j * num_residual * num_dim_p * indices_dim;
          const T *ptr_j = ptr_j_start + (r * indices_dim + dim) * num_dim_p;
          buf += ptr_j[k] * ptr_j[l];
        }
        atomicAdd(ptr_jtj + (k * num_dim_p + l), buf);
      }
    }
  }
}

template <typename T>
void JacobiBlockJtJOp(const T *dj, const int *d_indices, T *d_jtj, int num_dim_j,
                      int num_residual, int num_dim_p, int indices_dim) {
  JacobiBlockJtJKernel<<<(num_residual + 255) / 256, 256>>>(dj, d_indices, d_jtj, num_dim_j, num_residual,
                                                            num_dim_p, indices_dim);
}

template void JacobiBlockJtJOp<float>(const float *dj, const int *d_indices, float *d_jtj, int num_dim_j,
                                      int num_residual, int num_dim_p, int indices_dim);
