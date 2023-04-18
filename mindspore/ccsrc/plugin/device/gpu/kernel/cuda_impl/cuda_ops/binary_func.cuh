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
  // compare
  kGreater = 0,
  kLess = 1,
  kEqual = 2,
  kGreaterEqual = 3,
  kLessEqual = 4,
  kNotEqual = 5,
  kMaximum = 6,
  kMinimum = 7,

  // math
  kAdd = 8,
  kSub = 9,
  kMul = 10,
  kDiv = 11,
  kPower = 12,
  kRealDiv = 13,
  kFloorDiv = 14,
  kXdivy = 15,
  kDivNoNan = 16,
  kXlogy = 17,
  kMulNoNan = 18,
  kMod = 19,
  kFloorMod = 20,
  kSquaredDifference = 21,
  kAtan2 = 22,
  kLogicalAnd = 23,
  kLogicalOr = 24,
  kTruncateDiv = 25,
  kTruncateMod = 26,
  kBitwiseAnd = 27,
  kBitwiseOr = 28,
  kBitwiseXor = 29,
  kAbsGrad = 30,
  //complex
  kComplex = 31,

  kInvalid = INT_MAX,
};

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
struct BinaryFunc;

template <typename T>
struct BinaryFunc<BinaryOpType::kAdd> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 + val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 + val1; }
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 + val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kSub> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 - val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 - val1; }
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 - val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kMul> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 * val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, Complex<T> val1) const {
    return Complex<T>(val0.real * val1.real - val0.imag * val1.imag, val0.real * val1.imag + val0.imag * val1.real);
  }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 * val1; }
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 * val1; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kDiv> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(T val0, T val1) const { return val0 / val1; }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, Complex<T> val1) const {
    T val1_square = val1.real * val1.real + val1.imag * val1.imag;
    return Complex<T>(val0.real * val1.real + val0.imag * val1.imag / val1_square,
                      val0.imag * val1.real - val0.real * val1.imag / val1_square);
  }
  __device__ __forceinline__ Complex<T> operator()(Complex<T> val0, T val1) const { return val0 / val1; }
  __device__ __forceinline__ Complex<T> operator()(T val0, Complex<T> val1) const { return val0 / val1; }
};
// Basic function
template <typename T>
struct BinaryFunc<BinaryOpType::kGreater> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs > rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kLess> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs < rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kEqual> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs == rhs; }
  __device__ __host__ __forceinline__ bool operator()(const half &lhs, const half &rhs) {
    return abs(__half2float(lhs) - __half2float(rhs)) < 1e-9;
  }
  __device__ __host__ __forceinline__ bool operator()(const float &lhs, const float &rhs) {
    if (std::isinf(lhs) && std::isinf(rhs)) {
      return true;
    }
    return abs(lhs - rhs) < 1e-9;
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kGreaterEqual> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs >= rhs; }
  __device__ __host__ __forceinline__ bool operator()(const half &lhs, const half &rhs) {
    return abs(__half2float(lhs) - __half2float(rhs)) < 1e-9 ? true : (__half2float(lhs) > __half2float(rhs));
  }
  __device__ __host__ __forceinline__ bool operator()(const float &lhs, const float &rhs) {
    return abs(lhs - rhs) < 1e-9 ? true : (lhs > rhs);
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kLessEqual> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs <= rhs; }
  __device__ __host__ __forceinline__ bool operator()(const half &lhs, const half &rhs) {
    return abs(__half2float(lhs) - __half2float(rhs)) < 1e-9 ? true : (__half2float(lhs) < __half2float(rhs));
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kNotEqual> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs != rhs; }
  __device__ __host__ __forceinline__ bool operator()(const half &lhs, const half &rhs) {
    return abs(__half2float(lhs) - __half2float(rhs)) >= 1e-9;
  }
  __device__ __host__ __forceinline__ bool operator()(const float &lhs, const float &rhs) {
    return abs(lhs - rhs) >= 1e-9;
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kLogicalAnd> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs && rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kLogicalOr> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs || rhs; }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kMinimum> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs < rhs ? lhs : rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMaximum> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs > rhs ? lhs : rhs; }
};

#ifndef _WIN32
template <typename T>
struct BinaryFunc<BinaryOpType::kPower> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) {
    return static_cast<T>(pow(static_cast<double>(lhs), static_cast<double>(rhs)));
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    return __float2half(pow(__half2float(lhs), __half2float(rhs)));
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 base = __half22float2(lhs);
    float2 index = __half22float2(rhs);
    base.x = pow(base.x, index.x);
    base.y = pow(base.y, index.y);
    return __float22half2_rn(base);
  }
};
#else
template <typename T>
struct BinaryFunc<BinaryOpType::kPower> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) {
    return static_cast<T>(pow(static_cast<double>(lhs), static_cast<double>(rhs)));
  }
  __device__ __host__ __forceinline__ float operator()(const float &lhs, const float &rhs) { return pow(lhs, rhs); }
  __device__ __host__ __forceinline__ double operator()(const double &lhs, const double &rhs) { return pow(lhs, rhs); }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    return __float2half(pow(__half2float(lhs), __half2float(rhs)));
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 base = __half22float2(lhs);
    float2 index = __half22float2(rhs);
    base.x = pow(base.x, index.x);
    base.y = pow(base.y, index.y);
    return __float22half2_rn(base);
  }
};
#endif

template <typename T>
struct BinaryFunc<BinaryOpType::kRealDiv> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs / rhs); }
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const T &rhs) { return (lhs / rhs); }
  __device__ __host__ __forceinline__ Complex<T> operator()(const T &lhs, const Complex<T> &rhs) { return (lhs / rhs); }
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const Complex<T> &rhs) {
    return (lhs / rhs);
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseAnd> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs & rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseOr> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs | rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseXor> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs ^ rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kComplex> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const T &lhs, const T &rhs) { return Complex<T>(lhs, rhs); }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kAtan2> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return atan2f(lhs, rhs); }
  __device__ __host__ __forceinline__ double operator()(const double &lhs, const double &rhs) {
    return atan2(lhs, rhs);
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    float l = __half2float(lhs);
    float r = __half2float(rhs);
    float res = atan2f(l, r);
    return __float2half_rn(res);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 res;
    res.x = atan2f(l.x, r.x);
    res.y = atan2f(l.y, r.y);
    return __float22half2_rn(res);
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kTruncateMod> {
  __device__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T res = static_cast<T>(lhs - static_cast<int>(lhs / rhs) * rhs);
    return res;
  }
  __device__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    float l = __half2float(lhs);
    float r = __half2float(rhs);
    float res = l - static_cast<int>(l / r) * r;
    return __float2half_rn(res);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 res;
    res.x = l.x - static_cast<int>(l.x / r.x) * r.x;
    res.y = l.y - static_cast<int>(l.y / r.y) * r.y;
    return __float22half2_rn(res);
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kTruncateDiv> {
  __device__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    double lhs_d = static_cast<double>(lhs);
    double rhs_d = static_cast<double>(rhs);
    double res_d = trunc(lhs_d / rhs_d);
    T res = static_cast<T>(res_d);
    return res;
  }
  __device__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    half res = __hdiv(lhs, rhs);
    return htrunc(res);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 res;
    res.x = truncf(l.x / r.x);
    res.y = truncf(l.y / r.y);
    return __float22half2_rn(res);
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kSquaredDifference> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T diff = lhs - rhs;
    return diff * diff;
  }
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const Complex<T> &rhs) {
    Complex<T> diff = lhs - rhs;
    Complex<T> conj_diff(diff.real(), -diff.imag());
    return conj_diff * diff;
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kAbsGrad> {
  __device__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T zero = 0.0;
    return lhs < zero ? -rhs : lhs > zero ? rhs : zero;
  }
  __device__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    half2 zero(0.0, 0.0);
    return lhs < zero ? -rhs : lhs > zero ? rhs : zero;
  }
};

template <typename T>
struct BinaryFunc<BinaryOpType::FloorMod> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T res = lhs - floor(lhs / rhs) * rhs;
    res = (abs(res) > 1e-9) && ((res < 0.0) != (rhs < 0.0)) ? res + rhs : res;
    return res;
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    float l = __half2float(lhs);
    float r = __half2float(rhs);
    float res = l - floorf(l / r) * r;
    res = (abs(res) > 1e-9) && ((res < 0.0) != (r < 0.0)) ? res + r : res;
    return __float2half_rn(res);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 res;
    res.x = l.x - floorf(l.x / r.x) * r.x;
    res.y = l.y - floorf(l.y / r.y) * r.y;
    res.x = (abs(res.x) > 1e-9) && ((res.x < 0.0) != (r.x < 0.0)) ? res.x + r.x : res.x;
    res.y = (abs(res.y) > 1e-9) && ((res.y < 0.0) != (r.y < 0.0)) ? res.y + r.y : res.y;
    return __float22half2_rn(res);
  }
};
// the FloorModFunc specializations for uint32_t and uint64_t are there
// because of a 'more than one instance of overloaded function "std::abs"'
// error. I realize the specializations are exactly the same, but I found
// no good alternative.
template <>
struct FloorModFunc<int32_t> {
  __device__ __host__ __forceinline__ int32_t operator()(const int32_t &lhs, const int32_t &rhs) {
    int32_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    res = (res > 1e-9) && ((res < 0.0) != (rhs < 0.0)) ? res + rhs : res;
    return res;
  }
};

template <>
struct FloorModFunc<int64_t> {
  __device__ __host__ __forceinline__ int64_t operator()(const int64_t &lhs, const int64_t &rhs) {
    int64_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    res = (res > 1e-9) && ((res < 0.0) != (rhs < 0.0)) ? res + rhs : res;
    return res;
  }
};

template <>
struct FloorModFunc<uint32_t> {
  __device__ __host__ __forceinline__ int32_t operator()(const uint32_t &lhs, const uint32_t &rhs) {
    uint32_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    return res;
  }
};

template <>
struct FloorModFunc<uint64_t> {
  __device__ __host__ __forceinline__ int64_t operator()(const uint64_t &lhs, const uint64_t &rhs) {
    uint64_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    return res;
  }
};
#endif
