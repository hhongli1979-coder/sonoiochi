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

#include <stdio.h>
#include <math.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/sigmoid_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementswise_op_impl.cuh"

template <typename T>
struct SigmoidFunctor {
  T one_ = static_cast<T>(1.0);
  SigmoidFunctor() {}
  __device__ __forceinline__ T operator()(T x) const { return one_ / (one_ + exp(-x)); }
};

template <>
struct SigmoidFunctor<half> {
  half one_ = half(1.0);
  SigmoidFunctor() {}
  __device__ __forceinline__ half operator()(half x) const { return one_ / (one_ + hexp(-x)); }
};

template <>
struct SigmoidFunctor<Complex<float>> {
  Complex<float> one_{1.0, 0};
  SigmoidFunctor() {}
  __device__ __forceinline__ Complex<float> operator()(Complex<float> x) const { return one_ / (one_ + exp(-x)); }
};

template <>
struct SigmoidFunctor<Complex<double>> {
  Complex<double> one_{1.0, 0};
  SigmoidFunctor() {}
  __device__ __forceinline__ Complex<double> operator()(Complex<double> x) const { return one_ / (one_ + exp(-x)); }
};

template <typename T>
void Sigmoid(const T *input, T *output, const size_t count, cudaStream_t cuda_stream) {
  SigmoidFunctor<T> functor;
  cuda::elementwise::Unary(functor, (uint)(count), output, input, cuda_stream);
  return;
}

template CUDA_LIB_EXPORT void Sigmoid<double>(const double *input, double *output, const size_t count,
                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Sigmoid<float>(const float *input, float *output, const size_t count,
                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Sigmoid<half>(const half *input, half *output, const size_t count,
                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Sigmoid<Complex<float>>(const Complex<float> *input, Complex<float> *output,
                                                      const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Sigmoid<Complex<double>>(const Complex<double> *input, Complex<double> *output,
                                                       const size_t count, cudaStream_t cuda_stream);
