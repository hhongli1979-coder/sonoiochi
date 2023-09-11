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
struct UnaryFunc<ElementwiseOpType::kSin, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Sin<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSin);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSin);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kCos, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Cos<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kCos);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kCos);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kTan, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Tan<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kTan);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kTan);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kSinh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Sinh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kSinh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kSinh);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kCosh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Cosh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kCosh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kCosh);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kTanh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Tanh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kTanh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kTanh);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAsin, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Asin<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAsin);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAsin);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAcos, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Acos<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAcos);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAcos);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAtan, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Atan<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAtan);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAtan);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAsinh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}

  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Asinh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAsinh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAsinh);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAcosh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Acosh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAcosh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAcosh);
template <typename Type>
struct UnaryFunc<ElementwiseOpType::kAtanh, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return cuda::elementwise::Atanh<Type>(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kAtanh);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_COMPLEX_TYPE(ElementwiseOpType::kAtanh);
