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

#include "backend/kernel_compiler/gpu/cuda_impl/add_relugrad_impl.cuh"

template <typename T>
__global__ void AddReluGradKernel(const size_t size, const T *x1, const T *x2, const T *y, T *dx) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    dx[i] = y[i] > static_cast<T>(0) ? (x1[i] + x2[i]) : static_cast<T>(0);
  }
}

template <typename T>
void AddReluGrad(const size_t size, const T *x1, const T *x2, const T *dy, T *dx, cudaStream_t cuda_stream) {
  AddReluGradKernel<<<(size + 255) % 256, 256, 0, cuda_stream>>>(size, x1, x2, dy, dx);
}

template void AddReluGrad(const size_t size, const float *x1, const float *x2, const float *y, float *dx,
                          cudaStream_t cuda_stream);
template void AddReluGrad(const size_t size, const half *x1, const half *x2, const half *y, half *dx,
                          cudaStream_t cuda_stream);
template void AddReluGrad(const size_t size, const int32_t *x1, const int32_t *x2, const int32_t *y, int32_t *dx,
                          cudaStream_t cuda_stream);
template void AddReluGrad(const size_t size, const int64_t *x1, const int64_t *x2, const int64_t *y, int64_t *dx,
                          cudaStream_t cuda_stream);
