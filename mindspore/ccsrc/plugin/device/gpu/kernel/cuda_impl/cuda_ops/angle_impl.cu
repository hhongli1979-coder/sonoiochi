/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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
#include "angle_impl.cuh"
#include <math.h>

template <typename T>
struct Atan2Func {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return atan2f(lhs, rhs); }
};

//template <typename T, typename Func>
__global__ void Angle(const size_t size, T* input_real, T* input_imag, T* output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += gridDim.x * blockDim.x) {
      //output[pos] = Func()(input_imag[pos],input_real[pos]);
      output[pos] = Atan2Func(input_imag[pos],input_real[pos])
  }
}
template <typename T> // 函数模板定义
void CalAngle(const size_t size, T* input_real, T* input_imag, T* output, const uint32_t device_id, cudaStream_t cuda_stream) {
  // 运行在device(GPU)上的kernel代码，在此处调用。
  // GET_BLOCKS的入参为GPU上期望执行计算的总线程数量。
  //return Angle<T, Atan2Func<T>><<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input_real, input_imag, output);
  return Angle<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, input_real, input_imag, output);
}
// 函数模板显示实例化，在编译阶段生成实例，有利于提升运行时效率
template CUDA_LIB_EXPORT void CalAngle<float>(const size_t size, float* input_real, float* input_imag, float* output, const uint32_t device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalAngle<double>(const size_t size, double* input_real, double* input_imag, double* output, const uint32_t device_id, cudaStream_t cuda_stream);

