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
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_func.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_common.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/elementwise/elementwise_ops_impl.cuh"

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSigmoid, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return Type(1.0) / (Type(1.0) + cuda::elementwise::Exp<Type>(-val)); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSigmoid);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSigmoid);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kMish, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const {
    return val * cuda::elementwise::Tanh<Type>(cuda::elementwise::Log1p<Type>(cuda::elementwise::Exp<Type>(val)));
  }
};

template <>
struct UnaryFunc<ElementwiseOpType::kMish, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return val * __float2half(tanhf(log1pf(expf(__half2float(val))))); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kMish);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSoftsign, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return val / (Type(1.0) + cuda::elementwise::Abs<Type>(val)); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSoftsign);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSiLU, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return val / (Type(1.0) + cuda::elementwise::Exp<Type>(-val)); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSiLU);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSiLU);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kReLU, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const {
    Type zero = Type(0.0);
    return cuda::elementwise::IsNan<Type>(val) || (val > zero) ? val : zero;
  }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kReLU);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kReLU);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kReLU);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kReLU);

template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kSigmoidGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t input, const In1_t dout) const {
    return dout * cuda::elementwise::Conj<Out_t>(input * (Out_t(1.0) - input));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSigmoidGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSigmoidGrad);
template <typename In0_t, typename In1_t, typename Out_t>
struct BinaryFunc<ElementwiseOpType::kSiLUGrad, In0_t, In1_t, Out_t> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Out_t operator()(const In0_t dout, const In1_t input) const {
    Out_t one{1};
    Out_t mid = one / (one + cuda::elementwise::Exp<In0_t>(-input));
    return dout * mid * (one + input * (one - mid));
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSiLUGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSiLUGrad);

template <typename Type>
struct BinaryFunc<ElementwiseOpType::kReLUGrad, Type, Type, Type> {
  DEVICE_HOST BinaryFunc() {}
  DEVICE Type operator()(const Type dy, const Type y) const {
    Type zero = Type(0.0);
    return y > zero ? dy : zero;
  }
};
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kReLUGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kReLUGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kReLUGrad);
REGISTER_ELEMENTWISE_BINARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kReLUGrad);