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

#include "ops/test_ops.h"
#include "ops/ops_func_impl/cast.h"
#include "ops/test_value_utils.h"
#include "ops/test_ops_cmp_utils.h"

namespace mindspore {
namespace ops {
struct TestCastOpParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ValuePtr cast_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestCast : public TestOps, public testing::WithParamInterface<TestCastOpParams> {};

TEST_P(TestCast, cast_dyn_shape) {
  auto primitive = std::make_shared<Primitive>("Cast");
  ASSERT_NE(primitive, nullptr);
  const auto &param = GetParam();
  std::vector<abstract::AbstractBasePtr> input_args;
  if (param.x_shape.empty()) {
    auto x = std::make_shared<abstract::AbstractScalar>(param.x_type);
    input_args.push_back(std::move(x));
  } else {
    auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
    input_args.push_back(std::move(x));
  }
  auto cast_type = std::make_shared<abstract::AbstractScalar>(param.cast_type);
  ASSERT_NE(cast_type, nullptr);
  input_args.push_back(std::move(cast_type));
  auto infer_impl = std::make_shared<CastFuncImpl>();
  ASSERT_NE(infer_impl, nullptr);
  auto infer_shape = infer_impl->InferShape(primitive, input_args);
  ASSERT_NE(infer_shape, nullptr);
  auto infer_type = infer_impl->InferType(primitive, input_args);
  ASSERT_NE(infer_type, nullptr);

  auto expect_type = param.out_type;
  ASSERT_NE(expect_type, nullptr);
  TypeCompare(infer_type, expect_type);
  if (param.out_shape.empty()) {
    auto expect_shape = abstract::kNoShape;
    ASSERT_NE(expect_shape, nullptr);
    ShapeCompare(infer_shape, expect_shape);
  } else {
    auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
    ASSERT_NE(expect_shape, nullptr);
    ShapeCompare(infer_shape, expect_shape);
  }
}

INSTANTIATE_TEST_CASE_P(
  TestCastGroup, TestCast,
  testing::Values(TestCastOpParams{{2, 2}, kFloat32, CreatePyInt<int64_t>(kNumberTypeFloat64), {2, 2}, kFloat64},
                  TestCastOpParams{{2, -1}, kFloat32, CreatePyInt<int64_t>(kNumberTypeFloat64), {2, -1}, kFloat64},
                  TestCastOpParams{{-1, -1}, kFloat32, CreatePyInt<int64_t>(kNumberTypeFloat64), {-1, -1}, kFloat64},
                  TestCastOpParams{{-2}, kFloat32, CreatePyInt<int64_t>(kNumberTypeFloat64), {-2}, kFloat64},
                  TestCastOpParams{{}, kFloat32, CreatePyInt<int64_t>(kNumberTypeFloat64), {}, kFloat64}));
}  // namespace ops
}  // namespace mindspore
