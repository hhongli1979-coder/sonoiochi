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
struct UnaryFunc<ElementwiseOpType::kAbs, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Abs<Type>(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kAbs, uint8_t, uint8_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE uint8_t operator()(const uint8_t val) const { return val; }
};
template <>
struct UnaryFunc<ElementwiseOpType::kAbs, uint16_t, uint16_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE uint16_t operator()(const uint16_t val) const { return val; }
};
template <>
struct UnaryFunc<ElementwiseOpType::kAbs, uint32_t, uint32_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE uint32_t operator()(const uint32_t val) const { return val; }
};
template <>
struct UnaryFunc<ElementwiseOpType::kAbs, uint64_t, uint64_t> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE uint64_t operator()(const uint64_t val) const { return val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kAbs);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kAbs);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kAbs);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAbs);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAbs);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSquare, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return val * val; }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kSquare);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kSquare);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kSquare);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSquare);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSquare);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSqrt, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Sqrt<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kSqrt);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kSqrt);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kSqrt);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSqrt);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSqrt);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kRsqrt, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Rsqrt<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kRsqrt);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kRsqrt);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kExp, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Exp<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kExp);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kExp);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kExp);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kExp);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kExp);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kLog, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Log<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kLog);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kLog);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kLog1p, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Log1p<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kLog1p);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kLog1p);
