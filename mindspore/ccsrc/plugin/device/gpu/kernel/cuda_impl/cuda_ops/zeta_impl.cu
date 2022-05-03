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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/zeta_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"
#include "unsupported/Eigen/CXX11/Tensor"

template <typename T>
__global__ void CalZetaKernel(size_t size, const T *inputx, const T *inputy, T *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < element_num; pos += blockDim.x * gridDim.x) {
    // 算子具体实现写在这里
    output[pos] = Eigen::numext::zeta(inputx[pos], inputy[pos]);
  }
}

template <typename T>
void CalZeta(size_t size, const T *inputx, const T *inputy, T *output, const uint32_t &device_id,
             cudaStream_t cuda_stream) {
  CalZetaKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, inputx, inputy,
                                                                                           output);
}

template CUDA_LIB_EXPORT void CalZeta<float>(size_t size, const float *inputx, const float *inputy, float *output,
                                          const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalZeta<double>(size_t size, const double *inputx, const double *inputy, double *output,
                                           const uint32_t &device_id, cudaStream_t cuda_stream);
