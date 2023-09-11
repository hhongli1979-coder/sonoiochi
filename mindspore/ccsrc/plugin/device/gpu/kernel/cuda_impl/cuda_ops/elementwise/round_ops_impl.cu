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
struct UnaryFunc<ElementwiseOpType::kFloor, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return floor(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kFloor, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return floorf(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kFloor, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return hfloor(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kFloor);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kCeil, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return ceil(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kCeil, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return ceilf(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kCeil, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return hceil(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kCeil);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kTrunc, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return trunc(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kTrunc, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return truncf(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kTrunc, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return htrunc(val); }
};

#define TRUNC_OP_INT(T)                                    \
  template <>                                              \
  struct UnaryFunc<ElementwiseOpType::kTrunc, T, T> {      \
    DEVICE_HOST UnaryFunc() {}                             \
    DEVICE T operator()(const T val) const { return val; } \
  }
TRUNC_OP_INT(int8_t);
TRUNC_OP_INT(int16_t);
TRUNC_OP_INT(int32_t);
TRUNC_OP_INT(int64_t);
TRUNC_OP_INT(uint8_t);
TRUNC_OP_INT(uint16_t);
TRUNC_OP_INT(uint32_t);
TRUNC_OP_INT(uint64_t);
TRUNC_OP_INT(bool);

REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kTrunc);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_BOOL_TYPE(ElementwiseOpType::kTrunc);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kTrunc);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_UINT_TYPE(ElementwiseOpType::kTrunc);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kRound, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return nearbyintf(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kRound, double, double> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE double operator()(const double val) const { return nearbyint(val); }
};

REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_INT_TYPE(ElementwiseOpType::kRound);
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kRound);

template <typename Type>
struct UnaryFunc<ElementwiseOpType::kRint, Type, Type> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE Type operator()(const Type val) const { return rint(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kRint, float, float> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE float operator()(const float val) const { return rintf(val); }
};
template <>
struct UnaryFunc<ElementwiseOpType::kRint, half, half> {
  DEVICE_HOST UnaryFunc() {}
  DEVICE half operator()(const half val) const { return hrint(val); }
};
REGISTER_ELEMENTWISE_UNARY_OP_CUDA_FUNC_FLOAT_TYPE(ElementwiseOpType::kRint);
