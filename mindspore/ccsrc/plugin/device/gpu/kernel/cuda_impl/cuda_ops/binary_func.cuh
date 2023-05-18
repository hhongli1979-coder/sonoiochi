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
  kLogicalAnd = 6,
  kLogicalOr = 7,
  // math
  kMaximum = 8,
  kMinimum = 9,
  kAdd = 10,
  kSub = 11,
  kMul = 12,
  kDiv = 13,
  kPower = 14,
  kRealDiv = 15,
  kBitwiseAnd = 16,
  kBitwiseOr = 17,
  kBitwiseXor = 18,
  kMod = 19,
  kFloorMod = 20,
  kSquaredDifference = 21,
  kAtan2 = 22,
  kTruncateDiv = 23,
  kTruncateMod = 24,
  kAbsGrad = 25,
  kFloorDiv = 26,
  kDivNoNan = 27,
  kMulNoNan = 28,
  kXlogy = 29,
  kXdivy = 30,
  // complex
  kComplex = 31,
  kInvalid = INT_MAX,
};

template <BinaryOpType op, typename IN0, typename IN1, typename OUT>
struct BinaryFunc;

// compare
template <typename T>
struct BinaryFunc<BinaryOpType::kGreater, T, T, bool> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs > rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kLess, T, T, bool> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs < rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kEqual, T, T, bool> {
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
struct BinaryFunc<BinaryOpType::kGreaterEqual, T, T, bool> {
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
struct BinaryFunc<BinaryOpType::kLessEqual, T, T, bool> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs <= rhs; }
  __device__ __host__ __forceinline__ bool operator()(const half &lhs, const half &rhs) {
    return abs(__half2float(lhs) - __half2float(rhs)) < 1e-9 ? true : (__half2float(lhs) < __half2float(rhs));
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kNotEqual, T, T, bool> {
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
struct BinaryFunc<BinaryOpType::kMaximum, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return lhs > rhs ? lhs : rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMinimum, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return lhs < rhs ? lhs : rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kLogicalAnd, T, T, bool> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs && rhs; }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kLogicalOr, T, T, bool> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ bool operator()(const T &lhs, const T &rhs) { return lhs || rhs; }
};

// math
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kAdd, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ OUT operator()(IN0 val0, IN1 val1) const { return val0 + val1; }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kSub, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ OUT operator()(IN0 val0, IN1 val1) const { return val0 - val1; }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kMul, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ OUT operator()(IN0 val0, IN1 val1) const { return val0 * val1; }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kDiv, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ OUT operator()(IN0 val0, IN1 val1) const { return val0 / val1; }
};
template <typename T>
__device__ __host__ T abs_complex(const Complex<T> &x) {
  double res = 0.0;
  res = hypot(static_cast<double>(x.real()), static_cast<double>(x.imag()));
  return static_cast<T>(res);
}
template <typename T>
__device__ __host__ T arg_complex(const Complex<T> &x) {
  return atan2<T>(x.imag(), x.real());
}
template <typename T>
__device__ __host__ Complex<T> log_complex(const Complex<T> &x) {
  return Complex<T>(log(abs_complex<T>(x)), arg_complex<T>(x));
}
template <typename T>
__device__ __host__ Complex<T> exp_complex(const Complex<T> &x) {
  T imag_value = x.imag();
  if (isinf(x.real())) {
    if (x.real() < T(0)) {
      if (!isfinite(imag_value)) imag_value = T(1);
    } else if (imag_value == 0 || !isfinite(imag_value)) {
      if (isinf(imag_value)) {
        imag_value = T(NAN);
      }
      return Complex<T>(x.real(), imag_value);
    }
  } else if (isnan(x.real()) && x.imag() == 0) {
    return x;
  }
  T real_exp = exp(x.real());
  return Complex<T>(real_exp * cos(imag_value), real_exp * sin(imag_value));
}
template <typename T>
struct BinaryFunc<BinaryOpType::kPower, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    return static_cast<T>(pow(static_cast<double>(lhs), static_cast<double>(rhs)));
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    return __float2half(pow(__half2float(lhs), __half2float(rhs)));
  }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kPower, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const T &rhs) {
    OUT res(0.0, 0.0);
    OUT x(lhs);
    OUT y(rhs);
    res = exp_complex(y * log_complex(x));
    return res;
  }
};

template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kRealDiv, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ OUT operator()(const IN0 &lhs, const IN1 &rhs) { return (lhs / rhs); }
};

template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseAnd, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs & rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseOr, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs | rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kBitwiseXor, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return (lhs ^ rhs); }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMod, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T data_div = lhs / rhs;
    T data_div_min = data_div < 0.0 ? data_div : 0.0;
    T data_div_max = data_div > 0.0 ? data_div : 0.0;
    T data_div_max_floor = floorf(data_div_max);
    T data_div_min_ceil = ceilf(data_div_min);
    T data_div_res = data_div_max_floor + data_div_min_ceil;
    return lhs - data_div_res * rhs;
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    float l = __half2float(lhs);
    float r = __half2float(rhs);
    float data_div = l / r;
    float data_div_min = data_div < 0.0 ? data_div : 0.0;
    float data_div_max = data_div > 0.0 ? data_div : 0.0;
    float data_div_max_floor = floorf(data_div_max);
    float data_div_min_ceil = ceilf(data_div_min);
    float data_div_res = data_div_max_floor + data_div_min_ceil;
    return __float2half_rn(l - data_div_res * r);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 data_div;
    data_div.x = l.x / r.x;
    data_div.y = l.y / r.y;
    data_div.x = data_div.x < 0.0 ? ceilf(data_div.x) : floorf(data_div.x);
    data_div.y = data_div.y < 0.0 ? ceilf(data_div.y) : floorf(data_div.y);
    data_div.x = l.x - data_div.x * r.x;
    data_div.y = l.y - data_div.y * r.y;
    return __float22half2_rn(data_div);
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kFloorMod, T, T, T> {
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
  __device__ __host__ __forceinline__ int32_t operator()(const int32_t &lhs, const int32_t &rhs) {
    int32_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    res = (res > 0) && ((res < 0) != (rhs < 0)) ? res + rhs : res;
    return res;
  }
  __device__ __host__ __forceinline__ int64_t operator()(const int64_t &lhs, const int64_t &rhs) {
    int64_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    res = (res > 0) && ((res < 0) != (rhs < 0)) ? res + rhs : res;
    return res;
  }
  __device__ __host__ __forceinline__ uint32_t operator()(const uint32_t &lhs, const uint32_t &rhs) {
    uint32_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    return res;
  }
  __device__ __host__ __forceinline__ uint64_t operator()(const uint64_t &lhs, const uint64_t &rhs) {
    uint64_t res = lhs - floor(static_cast<double>(lhs) / static_cast<double>(rhs)) * rhs;
    return res;
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kSquaredDifference, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    T diff = lhs - rhs;
    return diff * diff;
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kSquaredDifference, Complex<T>, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const Complex<T> &rhs) {
    Complex<T> diff = lhs - rhs;
    Complex<T> conj_diff(diff.real(), -diff.imag());
    return conj_diff * diff;
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kAtan2, T, T, T> {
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
struct BinaryFunc<BinaryOpType::kTruncateDiv, T, T, T> {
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
struct BinaryFunc<BinaryOpType::kTruncateMod, T, T, T> {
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
struct BinaryFunc<BinaryOpType::kAbsGrad, T, T, T> {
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
struct BinaryFunc<BinaryOpType::kFloorDiv, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) { return floor(lhs / rhs); }
  __device__ __host__ __forceinline__ int64_t operator()(const int64_t &lhs, const int64_t &rhs) {
    return floor(static_cast<double>(lhs) / static_cast<double>(rhs));
  }
  __device__ __host__ __forceinline__ int32_t operator()(const int32_t &lhs, const int32_t &rhs) {
    return floor(static_cast<double>(lhs) / static_cast<double>(rhs));
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    return floorf(__half2float(lhs) / __half2float(rhs));
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    l.x = floorf(l.x / r.x);
    l.y = floorf(l.y / r.y);
    return __float22half2_rn(l);
  }
};
// DivNoNan check if rhs is less than epsilon
template <typename T>
struct BinaryFunc<BinaryOpType::kDivNoNan, T, T, T> {
  // default T is float
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    return rhs < kFloatEplison && rhs > -kFloatEplison ? 0.0 : (lhs / rhs);
  }
  __device__ __host__ __forceinline__ int operator()(const int &lhs, const int &rhs) {
    return rhs == 0 ? 0 : (lhs / rhs);
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    if (__half2float(rhs) < (0.00007) && __half2float(rhs) > -0.00007) {
      return static_cast<half>(0.0);
    }
    return __float2half_rn(__half2float(lhs) / __half2float(rhs));
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    if ((r.x < kFloatEplison && r.x > -kFloatEplison) && (r.y < kFloatEplison && r.y > -kFloatEplison)) {
      l.x = 0.0;
      l.y = 0.0;
    } else if ((r.x < kFloatEplison && r.x > -kFloatEplison)) {
      l.x = 0.0;
      l.y = l.y / r.y;
    } else if (r.y < kFloatEplison && r.y > -kFloatEplison) {
      l.x = l.x / r.x;
      l.y = 0.0;
    } else {
      l.x = l.x / r.x;
      l.y = l.y / r.y;
    }
    return __float22half2_rn(l);
  }
};
// convert to float to fix accuracy issue
// MulNoNan
template <typename T>
struct BinaryFunc<BinaryOpType::kMulNoNan, T, T, T> {
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    return rhs < kFloatEplison && rhs > -kFloatEplison ? 0.0 : (lhs * rhs);
  }
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const Complex<T> &rhs) {
    Complex<T> res(0.0, 0.0);
    if ((rhs.real() < kFloatEplison && rhs.real() > -kFloatEplison) ||
        (rhs.imag() < kFloatEplison && rhs.imag() > -kFloatEplison)) {
      return res;
    } else {
      Complex<T> x(lhs.real(), lhs.imag());
      Complex<T> y(rhs.real(), rhs.imag());
      res = x * y;
      return res;
    }
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    if ((r.x < kFloatEplison && r.x > -kFloatEplison) || (r.y < kFloatEplison && r.y > -kFloatEplison)) {
      l.x = 0.0;
      l.y = 0.0;
    } else {
      l.x = l.x * r.x;
      l.y = l.y * r.y;
    }
    return __float22half2_rn(l);
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    bool bool1 = __half2float(rhs) < (0.00001) && __half2float(rhs) > -0.00001;
    if (bool1) {
      return static_cast<half>(0.0);
    }
    return __float2half_rn(__half2float(lhs) * __half2float(rhs));
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMulNoNan, T, Complex<T>, Complex<T>> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const T &lhs, const Complex<T> &rhs) {
    Complex<T> res(0.0, 0.0);
    if ((lhs < 1e-15 && lhs > -1e-15) || (rhs.imag() < 1e-15 && rhs.imag() > -1e-15)) {
      return res;
    } else {
      Complex<T> x(rhs.real(), rhs.imag());
      Complex<T> y(lhs, lhs);
      res = x * y;
      return res;
    }
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kMulNoNan, Complex<T>, T, Complex<T>> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const Complex<T> &lhs, const T &rhs) {
    Complex<T> res(0.0, 0.0);
    if ((rhs < 1e-15 && rhs > -1e-15) || (lhs.imag() < 1e-15 && lhs.imag() > -1e-15)) {
      return res;
    } else {
      Complex<T> x(lhs.real(), lhs.imag());
      Complex<T> y(rhs, rhs);
      res = x * y;
      return res;
    }
  }
};
template <typename T>
struct BinaryFunc<BinaryOpType::kComplex, T, T, Complex<T>> {
  __device__ __host__ __forceinline__ Complex<T> operator()(const T &lhs, const T &rhs) { return Complex<T>(lhs, rhs); }
};

// XLogy check if lhs is less than epsilon, XLogy support half, float, double
template <typename T>
struct BinaryFunc<BinaryOpType::XLogy, T, T, T> {
  // default T is float
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    return lhs < kFloatEplison && lhs > -kFloatEplison ? 0.0 : (lhs * log(rhs));
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    return __float2half_rn(__half2float(lhs) * log(__half2float(rhs)));
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    l.x = (l.x * log(r.x));
    l.y = (l.y * log(r.y));
    return __float22half2_rn(l);
  }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kXlogy, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ OUT operator()(const IN0 &lhs, const IN1 &rhs) {
    OUT res(0.0, 0.0);
    OUT x(lhs);
    OUT y(rhs);
    OUT mid(0.5 * log(y.real() * y.real() + y.imag() * y.imag()), atan2(y.imag(), y.real()));
    res = x * mid;
    return res;
  }
};
// XDivy check if lhs is less than epsilon, XDivy support half, float, double
template <typename T>
struct BinaryFunc<BinaryOpType::kXdivy, T, T, T> {
  // default T is float
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) {
    return lhs < kFloatEplison && lhs > -kFloatEplison ? 0.0 : (lhs / rhs);
  }
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) {
    if (__half2float(lhs) < (0.00007) && __half2float(lhs) > -0.00007) {
      return static_cast<half>(0.0);
    }
    return __float2half_rn(__half2float(lhs) / __half2float(rhs));
  }
  __device__ __host__ __forceinline__ int operator()(const int &lhs, const int &rhs) {
    return lhs == 0 ? 0 : (lhs / rhs);
  }
  __device__ __host__ __forceinline__ half2 operator()(const half2 &lhs, const half2 &rhs) {
    float2 l = __half22float2(lhs);
    float2 r = __half22float2(rhs);
    float2 res;
    if ((l.x < kFloatEplison && l.x > -kFloatEplison) && (l.y < kFloatEplison && l.y > -kFloatEplison)) {
      res.x = 0.0;
      res.y = 0.0;
    } else if ((l.x < kFloatEplison && l.x > -kFloatEplison)) {
      res.x = 0.0;
      res.y = l.y / r.y;
    } else if (l.y < kFloatEplison && l.y > -kFloatEplison) {
      res.x = l.x / r.x;
      res.y = 0.0;
    } else {
      res.x = l.x / r.x;
      res.y = l.y / r.y;
    }
    return __float22half2_rn(res);
  }
};
template <typename IN0, typename IN1, typename OUT>
struct BinaryFunc<BinaryOpType::kXdivy, IN0, IN1, OUT> {
  __device__ __host__ __forceinline__ OUT operator()(const IN0 &lhs, const IN1 &rhs) {
    OUT res(0.0, 0.0);
    OUT x(lhs);
    OUT y(rhs);
    res = x / y;
    return res;
  }
};

#endif
