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
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/ger.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {

struct GerShape {
  ShapeVector x1_shape;
  ShapeVector x2_shape;
  ShapeVector out_shape;
};
struct GerType {
  TypePtr x1_type;
  TypePtr x2_type;
  TypePtr out_type;
};

class TestGer : public TestOps, public testing::WithParamInterface<std::tuple<GerShape, GerType>> {};

TEST_P(TestGer, ger_dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  GerFuncImpl ger_func_impl;
  auto prim = std::make_shared<Primitive>("Ger");
  auto x1 = std::make_shared<abstract::AbstractTensor>(dtype_param.x1_type, shape_param.x1_shape);
  auto x2 = std::make_shared<abstract::AbstractTensor>(dtype_param.x2_type, shape_param.x2_shape);
  auto expect_shape = std::make_shared<abstract::Shape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_type);
  ASSERT_NE(x1, nullptr);
  ASSERT_NE(x2, nullptr);

  auto out_shape = ger_func_impl.InferShape(prim, {x1, x2});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_dtype = ger_func_impl.InferType(prim, {x1, x2});
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

auto GerOpShapeTestCases = testing::ValuesIn({
  /* static */
  GerShape{{3}, {2}, {3, 2}},
  GerShape{{1}, {2}, {1, 2}},
  // /* dynamic shape */
  GerShape{{-1}, {5}, {-1, 5}},
  GerShape{{3}, {-1}, {3, -1}},
  /* dynamic rank */
  GerShape{{-2}, {-1}, {-1, -1}},
  GerShape{{3}, {-2}, {-1, -1}},
});

auto GerOpTypeTestCases = testing::ValuesIn({
  GerType{kFloat16, kFloat16, kFloat16},
  GerType{kFloat32, kFloat32, kFloat32},
  GerType{kFloat64, kFloat64, kFloat64},
});

INSTANTIATE_TEST_CASE_P(TestGer, TestGer, testing::Combine(GerOpShapeTestCases, GerOpTypeTestCases));
}  // namespace ops
}  // namespace mindspore
