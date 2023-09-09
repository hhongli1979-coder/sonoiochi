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
 * WITHType WARRANTIES OR CONDITIONS OF ANY KTypeD, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <unsupported/Eigen/SpecialFunctions>
#include <limits>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_impl.cuh"

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kErfinv, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return erfinv(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErfinv, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return erfinvf(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErfinv, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return __float2half(erfinvf(__half2float(val))); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kErfinv);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kErf, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return erf(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErf, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return erff(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErf, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return __float2half(erff(__half2float(val))); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kErf);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kErfc, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return erfc(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErfc, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return erfcf(val); }
};

template <>
struct UnaryFunc<ElementwiseOpType::kErfc, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return __float2half(erfcf(__half2float(val))); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kErfc);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kInvert, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return ~val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kInvert);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kInvert);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kInvert);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSign, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const {
    return val < Type(0.0) ? Type(-1.0) : (val > Type(0.0) ? Type(1.0) : Type(0.0));
  }
};

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSign, Complex<Type>, Complex<Type>> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Complex<Type> operator()(const Complex<Type> val) const {
    Type sum = cuda::elementwise::Sqrt<Type>(val.real() * val.real() + val.imag() * val.imag());
    if (sum != static_cast<Type>(0.0)) {
      return Complex<Type>(val.real() / sum, val.imag() / sum);
    } else {
      return Complex<Type>(0.0);
    }
  }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kSign);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSign);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSign);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kNeg, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return Type(-1) * val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kNeg);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kNeg);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kNeg);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kNeg);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kNeg);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kReciprocal, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const {
    if (val != Type(0)) {
      return Type(1.0) / val;
    }
    return std::numeric_limits<Type>::max() + Type(1);
  }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kReciprocal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kReciprocal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kReciprocal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kReciprocal);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kReciprocal);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kExpm1, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return expm1(val); }
};
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kExpm1, Complex<Type>, Complex<Type>> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Complex<Type> operator()(const Complex<Type> val) const { return exp(val) - Complex<Type>(1.0); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kExpm1, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return expm1f(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kExpm1, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return __float2half(expm1f(__half2float(val))); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kExpm1);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kExpm1);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kOnesLike, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return Type(1.0); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kOnesLike);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kOnesLike);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kOnesLike);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kOnesLike);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kOnesLike);
template <>
struct UnaryFunc<ElementwiseOpType::kLogicalNot, bool, bool> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE bool operator()(const bool val) const { return !val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kLogicalNot);

template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kZeta, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t val0, const In1_t val1) const {
    return Eigen::internal::scalar_zeta_op<Out_t>()(val0, val1);
  }
};
template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<ElementwiseOpType::kZeta, float, float, float>(
  const size_t num, const float *in0, const float *in1, float *out, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t ElementwiseOpsBinaryCudaFunc<ElementwiseOpType::kZeta, double, double, double>(
  const size_t num, const double *in0, const double *in1, double *out, cudaStream_t cuda_stream);
