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

#include "ops/ops_func_impl/fill.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "ops/gen_ops_name.h"

namespace mindspore {
namespace ops {
struct FillShapeParam {
  ValuePtr shape_value;
  ValuePtr value_scalar;
  TypePtr output_dtype;
  ShapeVector output_shape;
};

class TestFill : public TestOps, public testing::WithParamInterface<FillShapeParam> {};

TEST_P(TestFill, dyn_shape) {
  const auto param = GetParam();
  FillV2FuncImpl fill_v2_func_impl;
  auto prim = std::make_shared<Primitive>(kNameFillV2);

  auto shape = param.shape_value->ToAbstract();
  auto value = param.value_scalar->ToAbstract();
  auto except = std::make_shared<abstract::AbstractTensor>(param.output_dtype, param.output_shape);

  auto out_shape = fill_v2_func_impl.InferShape(prim, {shape, value});
  ASSERT_TRUE(*out_shape == *except->GetShape());
  auto out_dtype = fill_v2_func_impl.InferType(prim, {shape, value});
  ASSERT_TRUE(*out_dtype == *except->GetType());
}

auto fill_test_cases = testing::Values(
  FillShapeParam{
    CreateList({CreatePyInt(4), CreatePyInt(2), CreatePyInt(5)}), CreateScalar((float)1.0), kFloat32, {4, 2, 5}},
  FillShapeParam{CreateList({CreateScalar(kValueAny), CreatePyInt(2), CreatePyInt(3)}),
                 CreateScalar((int64_t)1.0),
                 kInt64,
                 {-1, 2, 3}});

INSTANTIATE_TEST_CASE_P(TestFill, TestFill, fill_test_cases);
}  // namespace ops
}  // namespace mindspore
