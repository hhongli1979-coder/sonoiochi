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
#include "ops/ops_func_impl/batch_matmul.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct BMMParams {
  ValuePtr transpose_a;
  ValuePtr transpose_b;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y_shape;
  TypePtr y_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestBMM : public TestOps, public testing::WithParamInterface<BMMParams> {};

TEST_P(TestBMM, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  auto transpose_a = param.transpose_a->ToAbstract();
  auto transpose_b = param.transpose_b->ToAbstract();
  ASSERT_NE(x, nullptr);
  ASSERT_NE(y, nullptr);
  ASSERT_NE(transpose_a, nullptr);
  ASSERT_NE(transpose_b, nullptr);
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  DoFuncImplInferAndCompare<ops::BatchMatMulFuncImpl>("BatchMatMul", {x, y, transpose_a, transpose_b}, expect_shape,
                                                      expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestBMM, TestBMM,
  testing::Values(
    // dyn_rank
    BMMParams{CreateScalar(true), CreateScalar(kValueAny), {3, 1, 2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32},
    BMMParams{CreateScalar(false), CreateScalar(kValueAny), {3, 1, 2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32},
    BMMParams{CreateScalar(kValueAny), CreateScalar(false), {-2}, kFloat32, {3, 3, 1}, kFloat32, {-2}, kFloat32},
    BMMParams{CreateScalar(kValueAny), CreateScalar(true), {-2}, kFloat32, {3, 3, 1}, kFloat32, {-2}, kFloat32},
    // static
    BMMParams{CreateScalar(false), CreateScalar(false), {2, 1, 3}, kFloat32, {3, 1}, kFloat32, {2, 1, 1}, kFloat32},
    BMMParams{CreateScalar(false), CreateScalar(true), {2, 1, 3}, kFloat32, {5, 3}, kFloat32, {2, 1, 5}, kFloat32},
    BMMParams{
      CreateScalar(true), CreateScalar(false), {2, 1, 3}, kFloat32, {5, 2, 1, 4}, kFloat32, {5, 2, 3, 4}, kFloat32},
    BMMParams{
      CreateScalar(true), CreateScalar(true), {2, 2, 3}, kFloat32, {5, 2, 4, 2}, kFloat32, {5, 2, 3, 4}, kFloat32},
    // dyn_shape
    BMMParams{CreateScalar(false), CreateScalar(false), {-1, -1, 3}, kFloat32, {3, 1}, kFloat32, {-1, -1, 1}, kFloat32},
    BMMParams{CreateScalar(false), CreateScalar(true), {2, 1, 3}, kFloat32, {-1, 3}, kFloat32, {2, 1, -1}, kFloat32},
    BMMParams{
      CreateScalar(true), CreateScalar(false), {2, 1, -1}, kFloat32, {-1, 2, 1, 4}, kFloat32, {-1, 2, -1, 4}, kFloat32},
    BMMParams{
      CreateScalar(true), CreateScalar(true), {2, 2, -1}, kFloat32, {5, 2, -1, 2}, kFloat32, {5, 2, -1, -1}, kFloat32},
    // mutable attr
    BMMParams{
      CreateScalar(kValueAny), CreateScalar(false), {2, 2, 3}, kFloat32, {-1, 1}, kFloat32, {2, -1, 1}, kFloat32},
    BMMParams{
      CreateScalar(false), CreateScalar(kValueAny), {2, 1, -1}, kFloat32, {4, 5}, kFloat32, {2, 1, -1}, kFloat32},
    BMMParams{CreateScalar(true),
              CreateScalar(kValueAny),
              {2, -1, 3},
              kFloat32,
              {5, 2, 5, 4},
              kFloat32,
              {5, 2, 3, -1},
              kFloat32},
    BMMParams{CreateScalar(kValueAny),
              CreateScalar(true),
              {2, 2, 3},
              kFloat32,
              {5, 2, 4, -1},
              kFloat32,
              {5, 2, -1, 4},
              kFloat32},
    BMMParams{CreateScalar(kValueAny),
              CreateScalar(kValueAny),
              {-1, 4, 1, 3},
              kFloat32,
              {1, 3, 1},
              kFloat32,
              {-1, 4, -1, -1},
              kFloat32},
    BMMParams{CreateScalar(false),
              CreateScalar(false),
              {-1, 4, 5, -1},
              kFloat32,
              {1, 2, -1},
              kFloat32,
              {-1, 4, 5, -1},
              kFloat32},
    // dyn shrink
    BMMParams{
      CreateScalar(true), CreateScalar(false), {-1, 4, -1, 3}, kFloat32, {1, 2, 4}, kFloat32, {-1, 4, 3, 4}, kFloat32},
    BMMParams{
      CreateScalar(false), CreateScalar(true), {-1, 4, 3, -1}, kFloat32, {1, 2, -1}, kFloat32, {-1, 4, 3, 2}, kFloat32},
    BMMParams{
      CreateScalar(true), CreateScalar(true), {-1, 4, -1, 5}, kFloat32, {1, 4, -1}, kFloat32, {-1, 4, 5, 4}, kFloat32},
    BMMParams{
      CreateScalar(false), CreateScalar(true), {-1, 1, 3}, kFloat32, {4, 5, 3}, kFloat32, {4, 1, 5}, kFloat32}));
}  // namespace ops
}  // namespace mindspore