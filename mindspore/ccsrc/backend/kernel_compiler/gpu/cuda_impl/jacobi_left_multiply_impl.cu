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

#include "backend/kernel_compiler/gpu/cuda_impl/jacobi_left_multiply_impl.cuh"

template <typename T>
__global__ void JacobiLeftMultipleKernel(const T *d_residual, const T *dj, T *jtr_res, int num_residual,
                                         int num_dim_p, int num_dim_j, int num_p, int indices_dim) {
  int jj = blockIdx.x * blockDim.x + threadIdx.x;
  int j = jj / num_dim_p;
  int l = jj % num_dim_p;
  if (j >= num_residual) {
    return;
  }

  const T *ptr_residual = d_residual + j * num_dim_j;
  const T *ptr_j = dj + j * indices_dim * num_dim_p;
  T *ptr_jtr = jtr_res + j * num_p;
  T val = 0;
  for (int k = 0; k < num_dim_j; ++k) {
    val += ptr_j[k * num_residual * num_dim_p * indices_dim + l] * ptr_residual[k];
  }
  ptr_jtr[l] = val;
}

template <typename T>
void JacobiLeftMultipleOp(const T *d_residual, const T *dj, T *jtr_res, int num_residual,
                          int num_dim_p, int num_dim_j, int num_p, int indices_dim) {
  JacobiLeftMultipleKernel<<<(num_residual * num_dim_p + 255) / 256 , 256>>>(
    d_residual, dj, jtr_res, num_residual, num_dim_p, num_dim_j, num_p, indices_dim);
}

template void JacobiLeftMultipleOp<float>(const float *d_residual, const float *dj, float *jtr_res, int num_residual,
                                          int num_dim_p, int num_dim_j, int num_p, int indices_dim);
