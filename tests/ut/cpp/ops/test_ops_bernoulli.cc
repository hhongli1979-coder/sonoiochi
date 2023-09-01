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
#include "include/backend/optimizer/helper.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ops/ops_func_impl/bernoulli.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct BernoulliParams {
  ValuePtr seed;
  ValuePtr offset;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y_shape;
  TypePtr y_type;
};

class TestBernoulli : public TestOps, public testing::WithParamInterface<BernoulliParams> {};

TEST_P(TestBernoulli, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto p = std::make_shared<abstract::AbstractTensor>(kInt64, ShapeVector{});
  auto seed = param.seed->ToAbstract();
  auto offset = param.offset->ToAbstract();
  ASSERT_NE(x, nullptr);
  ASSERT_NE(p, nullptr);
  ASSERT_NE(seed, nullptr);
  ASSERT_NE(offset, nullptr);
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.y_shape);
  auto expect_type = std::make_shared<TensorType>(param.y_type);
  DoFuncImplInferAndCompare<BernoulliFuncImpl>("Bernoulli", {x, p, seed, offset}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestBernoulli, TestBernoulli,
  testing::Values(
    BernoulliParams{CreateScalar(kValueAny), CreateScalar<int64_t>(0), {-1, 2, -1}, kFloat32, {-1, 2, -1}, kFloat32},
    BernoulliParams{
      CreateScalar<int64_t>(-1), CreateScalar(kValueAny), {2, 4, 2, 10}, kFloat32, {2, 4, 2, 10}, kFloat32},
    BernoulliParams{CreateScalar(kValueAny), CreateScalar(kValueAny), {-2}, kFloat32, {-2}, kFloat32}));
}  // namespace ops
}  // namespace mindspore