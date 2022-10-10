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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sparse_apply_centered_rms_prop_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
__device__ __forceinline__ T RsqrtFunc(T x) {
  return __frsqrt_rn(x);
}

template <>
__device__ __forceinline__ half RsqrtFunc(half x) {
  return hrsqrt(x);
}


template <typename T, typename S>
__global__ void SparseApplyCenteredRMSPropUpdate(const size_t size, const size_t indices_size, const bool use_locking,
                                           T *learning_rate, T *decay_rate,
                                           T *epsilon, T *momentum, const T *gradient, const S *indices,
                                           T *variable, T *mean_grad, T *mean_square, T *mom, T *variable_out) {
  const int inner_size = static_cast<int>(size / indices_size);
  const T con1 = static_cast<T>(1);
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
    const int index = pos / inner_size;
    const int inner_pos = pos % inner_size;
    const int grad_pos = pos;
    const int cur_pos = indices[index] * inner_size + inner_pos;

    mean_square[cur_pos] = (*decay_rate) * mean_square[cur_pos] + (con1 - (*decay_rate)) *
                            gradient[grad_pos] * gradient[grad_pos];
    mean_grad[cur_pos] = mean_grad[cur_pos] * (*decay_rate) + gradient[grad_pos] * (con1 - (*decay_rate));
    const T denom = mean_square[cur_pos] + (*epsilon) - mean_grad[cur_pos] * mean_grad[cur_pos];
    mom[cur_pos] = (*learning_rate) * gradient[grad_pos] * RsqrtFunc(denom) + mom[cur_pos] * (*momentum);
    variable_out[cur_pos] = variable[cur_pos] - mom[cur_pos];
  }
}
template <typename S>
__global__ void SparseApplyCenteredRMSPropUpdate(const size_t size, const size_t indices_size, const bool use_locking,
                                           half *learning_rate, half *decay_rate, half *epsilon,
                                           half *momentum, const half *gradient, const S *indices, half *variable,
                                           half *mean_grad, half *mean_square, half *mom, half *variable_out) {
  const int inner_size = static_cast<int>(size / indices_size);
  const float con1 = static_cast<float>(1);
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < static_cast<int>(size); pos += gridDim.x * blockDim.x) {
    const int index = pos / inner_size;
    const int inner_pos = pos % inner_size;
    const int grad_pos = pos;
    const int cur_pos = indices[index] * inner_size + inner_pos;

    mean_square[cur_pos] = static_cast<float>(*decay_rate) * static_cast<float>(mean_square[cur_pos]) +
                           static_cast<float>(con1 - static_cast<float>(*decay_rate)) *
                           static_cast<float>(gradient[grad_pos]) * static_cast<float>(gradient[grad_pos]);
    mean_grad[cur_pos] = static_cast<float>(mean_grad[cur_pos]) * static_cast<float>(*decay_rate) +
                         static_cast<float>(gradient[grad_pos]) * (con1 - static_cast<float>(*decay_rate));
    const float denom = static_cast<float>(mean_square[cur_pos]) + static_cast<float>(*epsilon) -
                        static_cast<float>(mean_grad[cur_pos]) * static_cast<float>(mean_grad[cur_pos]);
    mom[cur_pos] = static_cast<float>(*learning_rate) * static_cast<float>(gradient[grad_pos]) *
                   static_cast<float>(RsqrtFunc(denom)) + static_cast<float>(mom[cur_pos]) *
                   static_cast<float>(*momentum);
    variable_out[cur_pos] = static_cast<float>(static_cast<float>(variable[cur_pos]) -
                            static_cast<float>(mom[cur_pos]));
  }
}

template <typename T, typename S>
void CalSparseApplyCenteredRMSProp(const size_t size, const size_t indices_size,  const bool use_locking,
                                           T *learning_rate, T *decay_rate,
                                           T *epsilon, T *momentum, const T *gradient, const S *indices,
                                           T *variable, T *mean_grad, T *mean_square, T *mom, T *variable_out,
                                           cudaStream_t cuda_stream) {
  SparseApplyCenteredRMSPropUpdate<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(
    size, indices_size, use_locking, learning_rate, decay_rate, epsilon, momentum, gradient, indices, variable,
    mean_grad, mean_square, mom, variable_out);
}
template CUDA_LIB_EXPORT void CalSparseApplyCenteredRMSProp<half, int32_t>(const size_t size,
                                                                const size_t indices_size, const bool use_locking,
                                                                half *learning_rate, half *decay_rate, half *epsilon,
                                                                half *momentum, const half *gradient,
                                                                const int32_t *indices, half *variable,
                                                                half *mean_grad, half *mean_square, half *mom,
                                                                half *variable_out, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSparseApplyCenteredRMSProp<float, int32_t>(const size_t size,
                                                                const size_t indices_size, const bool use_locking,
                                                                float *learning_rate, float *decay_rate,
                                                                float *epsilon, float *momentum, const float *gradient,
                                                                const int32_t *indices, float *variable,
                                                                float *mean_grad, float *mean_square, float *mom,
                                                                float *variable_out, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSparseApplyCenteredRMSProp<float, int64_t>(const size_t size,
                                                                const size_t indices_size, const bool use_locking,
                                                                float *learning_rate, float *decay_rate,
                                                                float *epsilon, float *momentum, const float *gradient,
                                                                const int64_t *indices, float *variable,
                                                                float *mean_grad, float *mean_square, float *mom,
                                                                float *variable_out, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSparseApplyCenteredRMSProp<half, int64_t>(const size_t size,
                                                                const size_t indices_size, const bool use_locking,
                                                                half *learning_rate, half *decay_rate, half *epsilon,
                                                                half *momentum, const half *gradient,
                                                                const int64_t *indices, half *variable,
                                                                half *mean_grad, half *mean_square, half *mom,
                                                                half *variable_out, cudaStream_t cuda_stream);

