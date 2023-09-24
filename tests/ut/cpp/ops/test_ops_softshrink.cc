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

#include <memory>
#include <vector>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ops/nn_op_name.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/soft_shrink.h"
#include "ops/ops_func_impl/soft_shrink_grad.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct SoftShrinkParams {
  ValuePtr lambd;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestSoftShrink : public TestOps, public testing::WithParamInterface<SoftShrinkParams> {};

TEST_P(TestSoftShrink, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto lambd = param.lambd->ToAbstract();
  ASSERT_NE(x, nullptr);
  ASSERT_NE(lambd, nullptr);

  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  auto prim = std::make_shared<Primitive>("SoftShrink");
  auto infer = std::make_shared<ops::SoftShrinkFuncImpl>();
  auto out_abstract = abstract::MakeAbstract(infer->InferShape(prim, {x, lambd}), infer->InferType(prim, {x, lambd}));
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(
  TestSoftShrink, TestSoftShrink,
  testing::Values(SoftShrinkParams{CreateScalar<double>(0.5), {-1, 2, -1}, kFloat32, {-1, 2, -1}, kFloat32},
                  SoftShrinkParams{CreateScalar(kValueAny), {-1, 2, -1}, kFloat32, {-1, 2, -1}, kFloat32},
                  SoftShrinkParams{CreateScalar<double>(1.), {-2}, kFloat32, {-2}, kFloat32},
                  SoftShrinkParams{CreateScalar(kValueAny), {-2}, kFloat32, {-2}, kFloat32},
                  SoftShrinkParams{CreateScalar<double>(0.7), {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32},
                  SoftShrinkParams{CreateScalar(kValueAny), {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32}));

struct SoftShrinkGradParams {
  ValuePtr lambd;
  ShapeVector dy_shape;
  TypePtr dy_type;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestSoftShrinkGrad : public TestOps, public testing::WithParamInterface<SoftShrinkGradParams> {};

TEST_P(TestSoftShrinkGrad, dyn_shape) {
  const auto &param = GetParam();
  auto lambd = param.lambd->ToAbstract();
  auto dy = std::make_shared<abstract::AbstractTensor>(param.dy_type, param.dy_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(lambd, nullptr);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(dy, nullptr);

  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  auto prim = std::make_shared<Primitive>("SoftShrinkGrad");
  auto infer = std::make_shared<ops::SoftShrinkGradFuncImpl>();
  auto out_abstract =
    abstract::MakeAbstract(infer->InferShape(prim, {dy, x, lambd}), infer->InferType(prim, {dy, x, lambd}));
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(
  TestSoftShrinkGrad, TestSoftShrinkGrad,
  testing::Values(
    SoftShrinkGradParams{CreateScalar<double>(0.5), {-1, 2, -1}, kFloat32, {2, -1, -1}, kFloat32, {2, -1, -1}, kFloat32},
    SoftShrinkGradParams{CreateScalar(kValueAny), {-1, 2, -1}, kFloat32, {2, -1, -1}, kFloat32, {2, -1, -1}, kFloat32},
    SoftShrinkGradParams{CreateScalar<double>(0.6), {-2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32},
    SoftShrinkGradParams{CreateScalar(kValueAny), {-2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32},
    SoftShrinkGradParams{CreateScalar<double>(1.), {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32},
    SoftShrinkGradParams{CreateScalar(kValueAny), {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32}));
}  // namespace ops
}  // namespace mindspore