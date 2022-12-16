/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include <stdint.h>
#include <include/cuda_runtime.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/select_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementswise_op_impl.cuh"
#include "include/cuda_fp16.h"

template <typename T>
struct SelectFunctor {
  SelectFunctor() {}
  __device__ __forceinline__ T operator()(bool cond, T x, T y) const { return cond ? x : y; }
};

template <typename T>
void CalSelect(const bool *cond, const T *input_x, const T *input_y, T *output, const size_t count,
               cudaStream_t cuda_stream) {
  SelectFunctor<T> functor;
  cuda::elementwise::Ternary(functor, (uint)(count), output, cond, input_x, input_y, cuda_stream);
}

template CUDA_LIB_EXPORT void CalSelect<double>(const bool *cond, const double *input_x, const double *input_y,
                                                double *output, const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<float>(const bool *cond, const float *input_x, const float *input_y,
                                               float *output, const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<int>(const bool *cond, const int *input_x, const int *input_y, int *output,
                                             const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<half>(const bool *cond, const half *input_x, const half *input_y, half *output,
                                              const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<int64_t>(const bool *cond, const int64_t *input_x, const int64_t *input_y,
                                                 int64_t *output, const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<bool>(const bool *cond, const bool *input_x, const bool *input_y, bool *output,
                                              const size_t count, cudaStream_t cuda_stream);

template <typename T>
struct SelectFunctorInt {
  SelectFunctorInt() {}
  __device__ __forceinline__ T operator()(int cond, T x, T y) const { return (cond == 1) ? x : y; }
};

template <typename T>
void CalSelect(const int *cond, const T *input_x, const T *input_y, T *output, const size_t count,
               cudaStream_t cuda_stream) {
  SelectFunctorInt<T> functor;
  cuda::elementwise::Ternary(functor, (uint)(count), output, cond, input_x, input_y, cuda_stream);
}

template CUDA_LIB_EXPORT void CalSelect<int>(const int *cond, const int *input_x, const int *input_y, int *output,
                                             const size_t count, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalSelect<float>(const int *cond, const float *input_x, const float *input_y,
                                               float *output, const size_t count, cudaStream_t cuda_stream);
