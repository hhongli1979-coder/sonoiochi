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

#include "backend/kernel_compiler/gpu/cuda_impl/column_square_impl.cuh"
#include "backend/kernel_compiler/gpu/cuda_impl/util.cuh"

template <typename T>
__global__ void ColumnSquareKernel(const int *d_indices, T *d_column_norm, const T *dj, int residual_num,
                                   int num_dim_p, int num_dim_j, int indices_dim) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= residual_num) {
    return;
  }

  for (int dim = 0; dim < indices_dim; ++dim) {
    int index = d_indices[j * indices_dim + dim];
    T *ptr_column_norm = d_column_norm + index * num_dim_p;
    for (int k = 0; k < num_dim_p; ++k) {
      const T *ptr_jac = dj + (j * indices_dim + dim) * num_dim_p + k;
      T sum = 0;
      for (int l = 0; l < num_dim_j; ++l) {
        sum += *ptr_jac * *ptr_jac;
        ptr_jac += residual_num * num_dim_p * indices_dim;
      }
      atomicAdd(ptr_column_norm + k, sum);
    }
  }
}

template <typename T>
void ColumnSquareOp(const int *d_indices, T *d_column_norm, const T *dj, int residual_num,
                    int num_dim_p, int num_dim_j, int indices_dim) {
  ColumnSquareKernel<<<(residual_num + 255) / 256, 256>>>(d_indices, d_column_norm, dj, residual_num,
                                                          num_dim_p, num_dim_j, indices_dim);
}

template void ColumnSquareOp<float>(const int *d_indices, float *d_column_norm, const float *dj, int residual_num,
                                    int num_dim_p, int num_dim_j, int indices_dim);
