/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BINARY_FUNC_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_BINARY_FUNC_CUH_

#include <limits.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
constexpr int MAX_DIMS = 8;

enum class BinaryOpType {
  kGreater = 0,
  kLess = 1,
  kMaximum = 2,
  kMinimum = 3,
  kPower = 4,
  kRealDiv = 5,
  kMul = 6,
  kSub = 7,
  kAdd = 8,
  kFloorDiv = 9,
  kAbsGrad = 10,
  kDiv = 11,
  kDivNoNan = 12,
  kEqual = 13,
  kSquaredDifference = 14,
  kMod = 15,
  kFloorMod = 16,
  kAtan2 = 17,
  kGreaterEqual = 18,
  kLessEqual = 19,
  kNotEqual = 20,
  kLogicalAnd = 21,
  kLogicalOr = 22,
  kTruncateDiv = 23,
  kTruncateMod = 24,
  kComplex = 25,
  kXdivy = 26,
  kBitwiseAnd = 27,
  kBitwiseOr = 28,
  kBitwiseXor = 29,
  kMulNoNan = 30,
  kXlogy = 31,
  kInvalid = INT_MAX,
};
template <typename T>
using Complex = mindspore::utils::Complex<T>;

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
struct BinaryFunc;

template <typename T>
struct BinaryFunc<BinaryOpType::kAdd, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 + val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kAdd, Complex<T>, T, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 + val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kAdd, T, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 + val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kSub, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 - val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kSub, Complex<T>, T, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 - val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kSub, T, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 - val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kMul, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 * val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, Complex<T> val1) const {
    return Complex<T>(val0.real * val1.real - val0.imag * val1.imag, val0.real * val1.imag + val0.imag * val1.real);
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kMul, Complex<T>, T, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 * val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMul, T, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 * val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kDiv, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 / val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, Complex<T> val1) const {
    T val1_square = val1.real * val1.real + val1.imag * val1.imag;
    return Complex<T>(val0.real * val1.real + val0.imag * val1.imag / val1_square,
                      val0.imag * val1.real - val0.real * val1.imag / val1_square);
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kDiv, Complex<T>, T, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 / val1; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kDiv, T, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 / val1; }
};

#endif
