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

#include "backend/kernel_compiler/gpu/cuda_impl/jacobi_right_multiply_impl.cuh"

template <typename T>
__global__ void JacobiRightMultiplyKernel(const T *dp, const T *dj, const int *d_indices, T *d_residual,
                                          int num_residual, int num_dim_j, int num_dim_p, int indices_dim) {
  int jj = blockIdx.x * blockDim.x + threadIdx.x;
  int j = jj / num_dim_j;
  int k = jj % num_dim_j;
  if (j >= num_residual) {
    return;
  }
  for (int dim = 0; dim < indices_dim; ++dim) {
    int id = d_indices[j * indices_dim + dim];
    const T *ptr_p = dp + id * num_dim_p;

    const T *ptr_j = dj + num_dim_p * ((num_residual * k + j) * indices_dim + dim);
    T *ptr_residual = d_residual + j * num_dim_j + k;
    T val = 0;
    for (int l = 0; l < num_dim_p; ++l) {
      val += ptr_j[l] * ptr_p[l];
    }
    *ptr_residual += val;
  }
}

template <typename T>
void JacobiRightMultiplyOp(const T *dp, const T *dj, const int *d_indices, T *d_residual, int num_residual,
                           int num_dim_j, int num_dim_p, int indices_dim) {
  JacobiRightMultiplyKernel<<<(num_residual * num_dim_j + 255) / 256, 256>>>(
    dp, dj, d_indices, d_residual, num_residual, num_dim_j, num_dim_p, indices_dim);
}

template void JacobiRightMultiplyOp<float>(const float *dp, const float *dj, const int *d_indices,
                                           float *d_residual, int num_residual, int num_dim_j,
                                           int num_dim_p, int indices_dim);
