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

#include "backend/kernel_compiler/gpu/cuda_impl/add_relu_impl.cuh"

template <typename T>
__global__ void AddReluKernel(const size_t size, const T *x1, const T *x2, T *y) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x) {
    auto ret = x1[i] + x2[i];
    y[i] = ret > static_cast<T>(0) ? ret : static_cast<T>(0);
  }
}

template <typename T>
void AddRelu(const size_t size, const T *x1, const T *x2, T *y, cudaStream_t cuda_stream) {
  AddReluKernel<<<(size + 255) % 256, 256, 0, cuda_stream>>>(size, x1, x2, y);
}

template void AddRelu(const size_t size, const float *x1, const float *x2, float *y, cudaStream_t cuda_stream);
template void AddRelu(const size_t size, const half *x1, const half *x2, half *y, cudaStream_t cuda_stream);
template void AddRelu(const size_t size, const int32_t *x1, const int32_t *x2, int32_t *y, cudaStream_t cuda_stream);
template void AddRelu(const size_t size, const int64_t *x1, const int64_t *x2, int64_t *y, cudaStream_t cuda_stream);
