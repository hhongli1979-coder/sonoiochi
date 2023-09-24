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
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ops/nn_op_name.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/bce_with_logits_loss.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct BCEParams {
  ValuePtr reduction;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector l_shape;
  TypePtr l_type;
  ShapeVector w_shape;
  TypePtr w_type;
  ShapeVector pw_shape;
  TypePtr pw_type;
  ShapeVector y_shape;
  TypePtr y_type;
};

class TestBCE : public TestOps, public testing::WithParamInterface<BCEParams> {};

TEST_P(TestBCE, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);
  auto label = std::make_shared<abstract::AbstractTensor>(param.l_type, param.l_shape);
  ASSERT_NE(label, nullptr);
  auto weight = std::make_shared<abstract::AbstractTensor>(param.w_type, param.w_shape);
  ASSERT_NE(weight, nullptr);
  auto pos_weight = std::make_shared<abstract::AbstractTensor>(param.pw_type, param.pw_shape);
  ASSERT_NE(pos_weight, nullptr);
  auto reduction = param.reduction->ToAbstract();
  ASSERT_NE(reduction, nullptr);
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.y_shape);
  auto expect_type = std::make_shared<TensorType>(param.y_type);
  DoFuncImplInferAndCompare<ops::BCEWithLogitsLossFuncImpl>(
    "BCEWithLogitsLoss", {x, label, weight, pos_weight, reduction}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestBCE, TestBCE,
  testing::Values(
    // dyn rank
    BCEParams{CreateScalar(kValueAny),
              {5, 2, 9, 8},
              kFloat32,
              {5, 2, 9, 8},
              kFloat32,
              {2, 1, 8},
              kFloat32,
              {1, 8},
              kFloat32,
              {-2},
              kFloat32},
    BCEParams{
      CreateScalar<int64_t>(0), {-2}, kFloat32, {-2}, kFloat32, {2, 1, 8}, kFloat32, {1, 8}, kFloat32, {-2}, kFloat32},
    // dyn shrink
    BCEParams{
      CreateScalar<int64_t>(1), {-2}, kFloat32, {-2}, kFloat32, {2, 1, 8}, kFloat32, {1, 8}, kFloat32, {}, kFloat32},
    BCEParams{CreateScalar<int64_t>(2),
              {-2},
              kFloat32,
              {2, 2, 4, 8},
              kFloat32,
              {2, 1, 8},
              kFloat32,
              {-2},
              kFloat32,
              {},
              kFloat32},
    BCEParams{CreateScalar<int64_t>(0),
              {5, -1, -1, -1},
              kFloat32,
              {-1, 4, -1, -1},
              kFloat32,
              {1, 3, 1},
              kFloat32,
              {1, 1, 4},
              kFloat32,
              {5, 4, 3, 4},
              kFloat32},
    BCEParams{CreateScalar<int64_t>(0),
              {5, -1, -1, -1},
              kFloat32,
              {5, -1, -1, -1},
              kFloat32,
              {4, -1, -1},
              kFloat32,
              {1, -1, -1},
              kFloat32,
              {5, 4, -1, -1},
              kFloat32},
    BCEParams{CreateScalar<int64_t>(0),
              {5, -1, -1, -1},
              kFloat32,
              {5, -1, -1, -1},
              kFloat32,
              {4, -1, -1},
              kFloat32,
              {-1, 3, 4},
              kFloat32,
              {5, 4, 3, 4},
              kFloat32},
    // static
    BCEParams{CreateScalar<int64_t>(0),
              {5, 2, 9, 8},
              kFloat32,
              {5, 2, 9, 8},
              kFloat32,
              {2, 1, 8},
              kFloat32,
              {1, 8},
              kFloat32,
              {5, 2, 9, 8},
              kFloat32}));
}  // namespace ops
}  // namespace mindspore