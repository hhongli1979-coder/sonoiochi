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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/broadcast/broadcast_ops_impl.cuh"

// Xlogy check if lhs is less than epsilon, Xlogy support half, float, double
template <typename T>
struct BinaryFunc<BroadcastOpType::kXlogy, T, T, T, typename std::is_floating_point<T>::type> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  // default T is float
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) const {
    return lhs < cuda::elementwise::Eps<T>() && lhs > -cuda::elementwise::Eps<T>() ? 0.0 : (lhs * log(rhs));
  }
};
template <>
struct BinaryFunc<BroadcastOpType::kXlogy, half, half, half> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ half operator()(const half &lhs, const half &rhs) const {
    half zero = 0.0;
    half eps = 6.105e-5;
    return (lhs < eps && lhs > -eps) ? zero : __float2half_rn(__half2float(lhs) * log(__half2float(rhs)));
  }
};
template <typename IN, typename Out_t>
__device__ __host__ __forceinline__ Out_t CalMid(const IN &inp_val) {
  Out_t res(0.5 * log(inp_val * inp_val * 2), 1.0);
  return res;
}
template <>
__device__ __host__ __forceinline__ Complex<float> CalMid(const Complex<float> &inp_val) {
  Complex<float> res(0.5 * log(inp_val.real() * inp_val.real() + inp_val.imag() * inp_val.imag()),
                     atan2(inp_val.imag(), inp_val.real()));
  return res;
}
template <>
__device__ __host__ __forceinline__ Complex<double> CalMid(const Complex<double> &inp_val) {
  Complex<double> res(0.5 * log(inp_val.real() * inp_val.real() + inp_val.imag() * inp_val.imag()),
                      atan2(inp_val.imag(), inp_val.real()));
  return res;
}

template <typename IN>
__device__ __host__ __forceinline__ bool IsZero(const IN &inp_val) {
  return inp_val < cuda::elementwise::Eps<IN>() && inp_val > -cuda::elementwise::Eps<IN>();
}
template <>
__device__ __host__ __forceinline__ bool IsZero(const Complex<float> &inp_val) {
  return inp_val.real() < cuda::elementwise::Eps<float>() && inp_val.real() > -cuda::elementwise::Eps<float>() &&
         inp_val.imag() < cuda::elementwise::Eps<float>() && inp_val.imag() > -cuda::elementwise::Eps<float>();
}
template <>
__device__ __host__ __forceinline__ bool IsZero(const Complex<double> &inp_val) {
  return inp_val.real() < cuda::elementwise::Eps<double>() && inp_val.real() > -cuda::elementwise::Eps<double>() &&
         inp_val.imag() < cuda::elementwise::Eps<double>() && inp_val.imag() > -cuda::elementwise::Eps<double>();
}
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<BroadcastOpType::kXlogy, In0_t, In1_t, Complex<Out_t>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ Complex<Out_t> operator()(const In0_t &lhs, const In1_t &rhs) const {
    if (IsZero<In0_t>(lhs)) {
      Complex<Out_t> res(0.0, 0.0);
      return res;
    }
    Complex<Out_t> mid = CalMid<In1_t, Complex<Out_t>>(rhs);
    return lhs * mid;
  }
};
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BroadcastOpType::kXlogy);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(BroadcastOpType::kXlogy);

template <typename T>
struct BinaryFunc<BroadcastOpType::kSquaredDifference, T, T, T, typename std::is_arithmetic<T>::type> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) const {
    T diff = lhs - rhs;
    return diff * diff;
  }
};
template <>
struct BinaryFunc<BroadcastOpType::kSquaredDifference, half, half, half> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ half operator()(const half &lhs, const half &rhs) const {
    half diff = lhs - rhs;
    return diff * diff;
  }
};
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<BroadcastOpType::kSquaredDifference, In0_t, In1_t, Complex<Out_t>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ Complex<Out_t> operator()(const In0_t &lhs, const In1_t &rhs) const {
    Complex<Out_t> diff = lhs - rhs;
    Complex<Out_t> conj_diff(diff.real(), -diff.imag());
    return conj_diff * diff;
  }
};
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(BroadcastOpType::kSquaredDifference);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(BroadcastOpType::kSquaredDifference);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_INT_TYPE(BroadcastOpType::kSquaredDifference);

template <typename T>
struct BinaryFunc<BroadcastOpType::kAtan2, T, T, T, typename std::is_floating_point<T>::type> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) const { return atan2(lhs, rhs); }
};
template <typename T>
struct BinaryFunc<BroadcastOpType::kAtan2, T, T, T, typename std::is_integral<T>::type> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &lhs, const T &rhs) const {
    return static_cast<T>(atan2(static_cast<float>(lhs), static_cast<float>(rhs)));
  }
};
template <>
struct BinaryFunc<BroadcastOpType::kAtan2, half, half, half> {
  __device__ __host__ __forceinline__ half operator()(const half &lhs, const half &rhs) const {
    float l = __half2float(lhs);
    float r = __half2float(rhs);
    float res = atan2f(l, r);
    return __float2half_rn(res);
  }
};
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(BroadcastOpType::kAtan2);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_INT_TYPE(BroadcastOpType::kAtan2);

template <typename T>
struct BinaryFunc<BroadcastOpType::kAbsGrad, T, T, T> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __forceinline__ T operator()(const T &lhs, const T &rhs) const {
    T zero = 0.0;
    return lhs < zero ? -rhs : lhs > zero ? rhs : zero;
  }
};
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(BroadcastOpType::kAbsGrad);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_INT_TYPE(BroadcastOpType::kAbsGrad);
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_BOOL_TYPE(BroadcastOpType::kAbsGrad);

template <typename T>
struct BinaryFunc<BroadcastOpType::kComplex, T, T, Complex<T>> {
  __device__ __host__ __forceinline__ BinaryFunc() {}
  __device__ __host__ __forceinline__ Complex<T> operator()(const T &lhs, const T &rhs) const {
    return Complex<T>(lhs, rhs);
  }
};
REGISTER_BROADCAST_BINARY_OP_CUDA_FUNC_COMPLEX(BroadcastOpType::kComplex);

template <typename T>
struct UnaryFunc<BroadcastOpType::kCopy, T, T> {
  __device__ __host__ __forceinline__ UnaryFunc() {}
  __device__ __host__ __forceinline__ T operator()(const T &inp) const { return inp; }
};
REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(BroadcastOpType::kCopy);
REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_INT_TYPE(BroadcastOpType::kCopy);
REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_BOOL_TYPE(BroadcastOpType::kCopy);
REGISTER_BROADCAST_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(BroadcastOpType::kCopy);

template <typename In0_t, typename In1_t, typename In2_t, typename Out_t>
struct TernaryFunc<BroadcastOpType::kMatrixBandPart, In0_t, In1_t, In2_t, Out_t> {
  const int64_t *m_;
  const int64_t *n_;
  __device__ __host__ __forceinline__ TernaryFunc() {}
  __device__ __host__ __forceinline__ TernaryFunc(const std::vector<int64_t> &scalars) {
    this->m_ = scalars[0];
    this->n_ = scalars[1];
  }
  __device__ __host__ __forceinline__ Out_t operator()(const In0_t &x, const In1_t &lower, const In2_t &upper,
                                                       const size_t &pos) const {
    const size_t last_two_dim_offset = pos % (m_ * n_);
    int64_t ii = static_cast<int64_t>(last_two_dim_offset / n_);
    int64_t jj = static_cast<int64_t>(last_two_dim_offset % n_);
    // Note: the type of ii or jj can not be size_t.
    if ((lower < 0 || (ii - jj) <= lower) && (upper < 0 || (jj - ii) <= upper)) {
      return x;
    } else {
      return zero;
    }
  }
};

REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, char, int32_t, int32_t, char);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int16_t, int32_t, int32_t, int16_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int32_t, int32_t, int32_t, int32_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int64_t, int32_t, int32_t, int64_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, unsigned char, int32_t, int32_t,
                                             unsigned char);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint16_t, int32_t, int32_t, uint16_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint32_t, int32_t, int32_t, uint32_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint64_t, int32_t, int32_t, uint64_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, half, int32_t, int32_t, half);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, float, int32_t, int32_t, float);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, double, int32_t, int32_t, double);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, Complex<float>, int32_t, int32_t,
                                             Complex<float>);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, Complex<double>, int32_t, int32_t,
                                             Complex<double>);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, bool, int32_t, int32_t, bool);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, char, int64_t, int64_t, char);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int16_t, int64_t, int64_t, int16_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int32_t, int64_t, int64_t, int32_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, int64_t, int64_t, int64_t, int64_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, unsigned char, int64_t, int64_t,
                                             unsigned char);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint16_t, int64_t, int64_t, uint16_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint32_t, int64_t, int64_t, uint32_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, uint64_t, int64_t, int64_t, uint64_t);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, half, int64_t, int64_t, half);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, float, int64_t, int64_t, float);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, double, int64_t, int64_t, double);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, Complex<float>, int64_t, int64_t,
                                             Complex<float>);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, Complex<double>, int64_t, int64_t,
                                             Complex<double>);
REGISTER_BROADCAST_TERNARY_OP_CUDA_FUNC_TYPE(BroadcastOpType::kMatrixBandPart, bool, int64_t, int64_t, bool);
