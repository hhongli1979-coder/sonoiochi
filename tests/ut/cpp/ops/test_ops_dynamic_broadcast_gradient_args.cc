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

#include <vector>
#include <memory>

#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/dynamic_broadcast_gradient_args.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DynamicBroadcastGradientArgsShape {
  ValuePtr s0_value;
  ShapeVector s0_shape;
  ValuePtr s1_value;
  ShapeVector s1_shape;
  std::vector<ShapeVector> out_shape;
};

struct DynamicBroadcastGradientArgsDType {
  TypePtr s0_dtype;
  TypePtr s1_dtype;
  std::vector<TypePtr> out_dtype;
};

class TestDynamicBroadcastGradientArgs
    : public TestOps,
      public testing::WithParamInterface<
        std::tuple<DynamicBroadcastGradientArgsShape, DynamicBroadcastGradientArgsDType>> {};

TEST_P(TestDynamicBroadcastGradientArgs, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto dynamic_broadcast_gradient_args_func_impl = std::make_shared<DynamicBroadcastGradientArgsFuncImpl>();
  auto prim = std::make_shared<Primitive>("DynamicBroadcastGradientArgs");

  auto s0 = std::make_shared<abstract::AbstractTensor>(dtype_param.s0_dtype, shape_param.s0_shape);
  ASSERT_NE(s0, nullptr);
  s0->set_value(shape_param.s0_value);
  auto s1 = std::make_shared<abstract::AbstractTensor>(dtype_param.s1_dtype, shape_param.s1_shape);
  ASSERT_NE(s1, nullptr);
  s1->set_value(shape_param.s1_value);

  auto expect_shape = std::make_shared<abstract::TupleShape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<Tuple>(dtype_param.out_dtype);

  auto infer_shape = dynamic_broadcast_gradient_args_func_impl->InferShape(prim, {s0, s1});
  ASSERT_NE(infer_shape, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  auto infer_dtype = dynamic_broadcast_gradient_args_func_impl->InferType(prim, {s0, s1});
  ASSERT_NE(infer_dtype, nullptr);
  ASSERT_TRUE(*infer_dtype == *expect_dtype);
}

auto DynamicBroadcastGradientArgsDynTestCase = testing::ValuesIn({
  DynamicBroadcastGradientArgsShape{CreateTuple({int64_t(1), int64_t(3)}),
                                    {1, 2},
                                    {CreateTuple({int64_t(3), int64_t(1)})},
                                    {1, 2},
                                    {{-1, -1}, {-1, -1}}},
});

auto DynamicBroadcastGradientArgsDTypeTestCase = testing::ValuesIn({
  DynamicBroadcastGradientArgsDType{kInt32, kInt32, {kInt32, kInt32}},
  DynamicBroadcastGradientArgsDType{kInt64, kInt64, {kInt64, kInt64}},
});

INSTANTIATE_TEST_CASE_P(TestDynamicBroadcastGradientArgsGroup, TestDynamicBroadcastGradientArgs,
                        testing::Combine(DynamicBroadcastGradientArgsDynTestCase,
                                         DynamicBroadcastGradientArgsDTypeTestCase));
}  // namespace ops
}  // namespace mindspore