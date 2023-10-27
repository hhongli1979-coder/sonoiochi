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
#include "ops/ops_func_impl/sort.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct SortParams {
  ValuePtr axis;
  ValuePtr descending;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y1_shape;
  ShapeVector y2_shape;
};

class TestSort : public TestOps, public testing::WithParamInterface<SortParams> {};

TEST_P(TestSort, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto axis = param.axis->ToAbstract();
  auto descending = param.descending->ToAbstract();
  ASSERT_NE(x, nullptr);
  ASSERT_NE(axis, nullptr);
  ASSERT_NE(descending, nullptr);
  auto expect_shape = std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{
    std::make_shared<abstract::TensorShape>(param.y1_shape), std::make_shared<abstract::TensorShape>(param.y2_shape)});
  auto expect_type = std::make_shared<Tuple>(
    std::vector<TypePtr>{std::make_shared<TensorType>(param.x_type), std::make_shared<TensorType>(kInt32)});
  DoFuncImplInferAndCompare<SortFuncImpl>("Sort", {x, axis, descending}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestSort, TestSort,
  testing::Values(
    SortParams{CreateScalar<int64_t>(-1), CreateScalar(kValueAny), {-1, 2, -1}, kFloat32, {-1, 2, -1}, {-1, 2, -1}},
    SortParams{CreateScalar(kValueAny), CreateScalar(false), {-1, 2, -1}, kFloat32, {-1, 2, -1}, {-1, 2, -1}},
    SortParams{CreateScalar<int64_t>(0), CreateScalar(kValueAny), {-2}, kFloat32, {-2}, {-2}},
    SortParams{CreateScalar(kValueAny), CreateScalar(true), {-2}, kFloat32, {-2}, {-2}},
    SortParams{CreateScalar<int64_t>(1), CreateScalar(kValueAny), {2, 3, 4}, kFloat32, {2, 3, 4}, {2, 3, 4}},
    SortParams{CreateScalar(kValueAny), CreateScalar(false), {2, 3, 4}, kFloat32, {2, 3, 4}, {2, 3, 4}}));
}  // namespace ops
}  // namespace mindspore