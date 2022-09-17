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

#include "reduce_std_impl.cuh"

template <typename T>
__device__ __forceinline__ T SqrtFunc(T input) {
  return sqrt(input);
}

template <>
__device__ __forceinline__ half SqrtFunc(half input) {
  return hsqrt(input);
}

template <typename T>
__global__ void RunReduceStdWithAxis(int stride, T length, int output_size, int64_t *real_pos_ptr,
                                     T *input_addr, T *output_mean_addr, T *output_std_addr) {
  for (size_t start = blockIdx.x * blockDim.x + threadIdx.x; start < output_size; start += blockDim.x * gridDim.x) {
    int pos = start * stride;
    int begin = pos;
    T sum = static_cast<T>(0.0);
    T deviation = static_cast<T>(0.0);
    while ((pos - begin) < stride) {
      sum += input_addr[real_pos_ptr[pos]];
      deviation += input_addr[real_pos_ptr[pos]] * input_addr[real_pos_ptr[pos]];
      pos++;
    }
    output_mean_addr[start] = sum / static_cast<T>(stride);
    T result = deviation - static_cast<T>(2.0) * sum * output_mean_addr[start] +
               static_cast<T>(stride) * output_mean_addr[start] * output_mean_addr[start];
    output_std_addr[start] = SqrtFunc(result / length);
  }
  return;
}

template <typename T>
__global__ void RunReduceStd(T length, int input_size, T *input_addr, T *output_mean_addr, T *output_std_addr) {
  T sum = input_addr[0];
  for (size_t i = 1; i < input_size; ++i) {
    sum += input_addr[i];
  }
  *output_mean_addr = sum / static_cast<T>(input_size);
  T deviation = static_cast<T>(0.0);
  for (size_t j = 0; j < input_size; j++) {
    deviation += (input_addr[j] - output_mean_addr[0]) * (input_addr[j] - output_mean_addr[0]);
  }
  output_std_addr[0] = SqrtFunc(deviation / length);
  return;
}

template <typename T>
void CalReduceStd(T length, int input_size, T *input_num, T *output_mean_addr, T *output_std_addr,
                  const uint32_t &device_id, cudaStream_t cuda_stream) {
  RunReduceStd<<<CUDA_BLOCKS(device_id, input_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      length, input_size, input_num, output_mean_addr, output_std_addr);
  return;
}

template <typename T>
void CalReduceStdWithAxis(int stride, T length, int output_size, int64_t *real_pos_ptr,
                          T *input_addr, T *output_mean_addr, T *output_std_addr,
                          const uint32_t &device_id, cudaStream_t cuda_stream) {
  RunReduceStdWithAxis<<<CUDA_BLOCKS(device_id, output_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    stride, length, output_size, real_pos_ptr, input_addr, output_mean_addr, output_std_addr);
  return;
}

template CUDA_LIB_EXPORT void CalReduceStd<half>(half length, int input_size, half *input_addr,
                                                 half *output_mean_addr, half *output_std_addr,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStd<float>(float length, int input_size, float *input_addr,
                                                  float *output_mean_addr, float *output_std_addr,
                                                  const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStd<double>(double length, int input_size, double *input_addr,
                                                   double *output_mean_addr, double *output_std_addr,
                                                   const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStdWithAxis<half>(int stride, half length, int output_size,
                                                         int64_t *real_pos_ptr, half *input_addr,
                                                         half *output_mean_addr, half *output_std_addr,
                                                         const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStdWithAxis<float>(int stride, float length, int output_size,
                                                          int64_t *real_pos_ptr, float *input_addr,
                                                          float *output_mean_addr, float *output_std_addr,
                                                          const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalReduceStdWithAxis<double>(int stride, double length, int output_size,
                                                           int64_t *real_pos_ptr, double *input_addr,
                                                           double *output_mean_addr, double *output_std_addr,
                                                           const uint32_t &device_id, cudaStream_t cuda_stream);
