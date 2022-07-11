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

#include <vector>
#include <iostream>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex_abs_impls.cuh"
#include "include/cuda_fp16.h"

template <typename T, typename S>
__global__ void ComplexAbsKernel(const size_t nums, const T *x, S *y) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nums; pos += blockDim.x * gridDim.x) {
    S r = x[pos].real();
    S i = x[pos].imag();
    y[pos] = sqrt(r * r + i * i);
  }
  return;
}

template <typename T, typename S>
void ComplexAbs(const size_t nums, const T *x0, S *y, const uint32_t &device_id, cudaStream_t stream) {
  return ComplexAbsKernel<<<CUDA_BLOCKS(device_id, nums), CUDA_THREADS(device_id), 0, stream>>>(nums, x0, y);
}

template <typename T>
using Complex = mindspore::utils::Complex<T>;
template CUDA_LIB_EXPORT void ComplexAbs<Complex<float>, float>(const size_t nums, const Complex<float> *x0,
                                                                float *y, const uint32_t &device_id,
                                                                cudaStream_t stream);
template CUDA_LIB_EXPORT void ComplexAbs<Complex<double>, double>(const size_t nums, const Complex<double> *x0,
                                                                  double *y, const uint32_t &device_id,
                                                                  cudaStream_t stream);

