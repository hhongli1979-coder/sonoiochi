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
#include <math.h>
#include "hamming_window_impl.cuh"

template <typename S>
__global__ void HammingWindowOne(const size_t size, const double N, const double PI, const float alpha, const float beta,S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    output[pos] = static_cast<S>(1);
  }
  return;
}

template <typename S>
__global__ void HammingWindow(const size_t size, const double N, const double PI,const float alpha, const float beta, S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    //double out = 0.42 - 0.5 * cos((2 * PI * pos) / (N - 1)) + 0.08 * cos((4 * PI * pos) / (N - 1));
    double out = alpha - beta *cos((2 * pos * PI) / ( N - 1));
    //double out =N;
    output[pos] = static_cast<S>(out);
  }
  return;
}

template <typename T, typename S>
void HammingWindow(const size_t size, const T *input, const float alpha, const float beta, const bool periodic, S *output, const uint32_t &device_id,
                       cudaStream_t cuda_stream) {
  const double PI = acos(-1);//在数学上就是等于 pi 的值
  //alpha beta size &device_id 是在kernel。cc调用时已经赋予的值
  T N = 0;
  cudaMemcpy(&N, &input[0], sizeof(T), cudaMemcpyDeviceToHost);
  if (N == 1) {
      //调用核函数,
    HammingWindowOne<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, N, PI, alpha,beta,output);
    //其中变量的含义是<<<线程块的个数,每个线程块中线程的个数>>>
//一个核函数被执行的次数就是两个参数的乘积
  } else {
    N = periodic ? static_cast<double>(N + 1) : static_cast<double>(N);
    HammingWindow<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, N, PI,alpha,beta, output);
  }
  return;
}



//// 函数模板显示实例化，在编译阶段生成实例，有利于提升运行时效率
template
CUDA_LIB_EXPORT void HammingWindow<int, half>(const size_t size, const int *input, const float alpha, const float beta, const bool periodic,
                                                  half *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void HammingWindow<int64_t, half>(const size_t size, const int64_t *input, const float alpha, const float beta, const bool periodic,
                                                      half *output, const uint32_t &device_id,
                                                      cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void HammingWindow<int, float>(const size_t size, const int *input, const float alpha, const float beta, const bool periodic,
                                                   float *output, const uint32_t &device_id,
                                                   cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void HammingWindow<int64_t, float>(const size_t size, const int64_t *input, const float alpha, const float beta, const bool periodic,
                                                       float *output, const uint32_t &device_id,
                                                       cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void HammingWindow<int, double>(const size_t size, const int *input, const float alpha, const float beta, const bool periodic,
                                                    double *output, const uint32_t &device_id,
                                                    cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void HammingWindow<int64_t, double>(const size_t size, const int64_t *input, const float alpha, const float beta, const bool periodic,
                                                        double *output, const uint32_t &device_id,
                                                        cudaStream_t cuda_stream);
