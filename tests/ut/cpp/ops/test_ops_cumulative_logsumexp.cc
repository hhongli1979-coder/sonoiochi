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
#include "ops/ops_func_impl/cumulative_logsumexp.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/ms_context.h"
#include "ops/test_ops.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace ops {
struct CumulativeLogsumexpParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector axis_shape;
  TypePtr axis_type;
  ValuePtr axis_value;
  ValuePtr exclusive;
  ValuePtr reverse;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestCumulativeLogsumexp : public TestOps, public testing::WithParamInterface<CumulativeLogsumexpParams> {};

TEST_P(TestCumulativeLogsumexp, cumulative_logsumexp_dyn_shape) {
  const auto &param = GetParam();
  CumulativeLogsumexpFuncImpl cumulative_logsumex_impl;
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(expect, nullptr);
  auto prim = std::make_shared<Primitive>(kNameCumulativeLogsumexp);
  auto axis = std::make_shared<abstract::AbstractTensor>(param.axis_type, param.axis_shape);
  axis->set_value(param.axis_value);
  ASSERT_NE(axis, nullptr);
  auto exclusive = param.exclusive->ToAbstract();
  auto reverse = param.reverse->ToAbstract();
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(param.out_type);
  auto out_shape = cumulative_logsumex_impl.InferShape(prim, {x, axis, exclusive, reverse});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_type = cumulative_logsumex_impl.InferType(prim, {x, axis, exclusive, reverse});
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

INSTANTIATE_TEST_CASE_P(
  TestCumulativeLogsumexp, TestCumulativeLogsumexp,
  testing::Values(
    CumulativeLogsumexpParams{
      {2, 3, 4}, kFloat32, {}, kInt64, kValueAny, MakeValue(true), MakeValue(true), {2, 3, 4}, kFloat32},
    CumulativeLogsumexpParams{
      {-1, 3, 4}, kFloat32, {}, kInt64, kValueAny, MakeValue(true), MakeValue(true), {-1, 3, 4}, kFloat32},
    CumulativeLogsumexpParams{
      {-2}, kFloat32, {}, kInt64, kValueAny, MakeValue(true), MakeValue(true), {-2}, kFloat32}));

}  // namespace ops
}  // namespace mindspore
