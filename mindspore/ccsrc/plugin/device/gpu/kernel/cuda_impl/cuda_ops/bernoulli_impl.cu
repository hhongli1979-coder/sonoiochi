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

#include <stdint.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/bernoulli_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"

template <typename T, typename S>
__global__ void BernoulliForwardKernel(const T *input, S *output, float *rand_f, const size_t num_count) {
  float drop_f;  // used in output calculations. Either 0.0 or 1.0.
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_count; i += blockDim.x * gridDim.x) {
    drop_f = rand_f[i] <= input[i];
    output[i] = static_cast<S>(drop_f);
  }
}

template <typename T, typename S>
void BernoulliForward(const T *input, S *output, float *rand_f, const size_t num_count, const uint32_t &device_id,
                      cudaStream_t cuda_stream) {
  BernoulliForwardKernel<<<CUDA_BLOCKS(device_id, num_count), CUDA_THREADS(device_id), 0, cuda_stream>>>(input, output,
                                                                                                         rand_f,
                                                                                                         num_count);
}

template CUDA_LIB_EXPORT void BernoulliForward<float, float>(const float *input, float *output, float *rand_f,
                                                             const size_t num_count, const uint32_t &device_id,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, double>(const float *input, double *output, float *rand_f,
                                                              const size_t num_count, const uint32_t &device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, bool>(const float *input, bool *output, float *rand_f,
                                                            const size_t num_count, const uint32_t &device_id,
                                                            cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void BernoulliForward<double, float>(const double *input, float *output, float *rand_f,
                                                              const size_t num_count, const uint32_t &device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, double>(const double *input, double *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, bool>(const double *input, bool *output, float *rand_f,
                                                             const size_t num_count, const uint32_t &device_id,
                                                             cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void BernoulliForward<float, int8_t>(const float *input, int8_t *output, float *rand_f,
                                                              const size_t num_count, const uint32_t &device_id,
                                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, uint8_t>(const float *input, uint8_t *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, int16_t>(const float *input, int16_t *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, int32_t>(const float *input, int32_t *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<float, int64_t>(const float *input, int64_t *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void BernoulliForward<double, int8_t>(const double *input, int8_t *output, float *rand_f,
                                                               const size_t num_count, const uint32_t &device_id,
                                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, uint8_t>(const double *input, uint8_t *output, float *rand_f,
                                                                const size_t num_count, const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, int16_t>(const double *input, int16_t *output, float *rand_f,
                                                                const size_t num_count, const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, int32_t>(const double *input, int32_t *output, float *rand_f,
                                                                const size_t num_count, const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void BernoulliForward<double, int64_t>(const double *input, int64_t *output, float *rand_f,
                                                                const size_t num_count, const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);
