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
__global__ void JacobiLeftMultipleKernel(long *d_indices, T *d_residual, T *dj, T *jtr_res,
                                         int num_residual, int num_dim_p, int num_dim_j, int indices_dim) {
  for (int j = 0; j < num_residual; ++j) {
    for (int dim = 0; dim < indices_dim; ++dim) {
      int id = d_indices[j * indices_dim + dim];
      T *ptr_residual = d_residual + j * num_dim_j;
      T *ptr_j = dj + (j * indices_dim + dim) * num_dim_p;
      T *ptr_jtr = jtr_res + id * num_dim_p;
      for (int k = 0; k < num_dim_j; ++k) {
        for (int l = 0; l < num_dim_p; ++l) {
          T *ptr = ptr_jtr + l;
          T val = ptr_j[l] * ptr_residual[k];
          *ptr += val;
        }
        ptr_j += num_residual * num_dim_p * indices_dim;
      }
    }
  }
}

template <typename T>
void JacobiLeftMultipleOp(long *d_indices, T *d_residual, T *dj, T *jtr_res,
                          int num_residual, int num_dim_p, int num_dim_j, int indices_dim) {
  JacobiLeftMultipleKernel<<<1, 256>>>(d_indices, d_residual, dj, jtr_res, num_residual,
                                       num_dim_p, num_dim_j, indices_dim);
}

template void JacobiLeftMultipleOp<float>(long *d_indices, float *d_residual, float *dj, float *jtr_res,
                                          int num_residual, int num_dim_p, int num_dim_j, int indices_dim);
