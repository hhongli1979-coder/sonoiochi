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
#include "ops/ops_func_impl/tril.h"
#include "ops/ops_func_impl/triu.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
struct TrixParams {
  ShapeVector x_shape;
  TypePtr x_type;
  std::pair<bool, int64_t> diagonal_value;
  bool is_tril;
};

class TestTrix : public TestOps, public testing::WithParamInterface<TrixParams> {};

TEST_P(TestTrix, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);

  abstract::AbstractScalarPtr diagonal;
  if (param.diagonal_value.first) {
    diagonal = std::make_shared<abstract::AbstractScalar>(param.diagonal_value.second);
  } else {
    diagonal = std::make_shared<abstract::AbstractScalar>(kValueAny, kInt64);
  }
  ASSERT_NE(diagonal, nullptr);

  abstract::AbstractBasePtrList input_args = {x, diagonal};
  auto expect_shape = std::make_shared<abstract::Shape>(param.x_shape);
  auto expect_type = std::make_shared<TensorType>(param.x_type);
  if (param.is_tril) {
    DoFuncImplInferAndCompare<TrilFuncImpl>("Tril", input_args, expect_shape, expect_type);
  } else {
    DoFuncImplInferAndCompare<TriuFuncImpl>("Triu", input_args, expect_shape, expect_type);
  }
}

INSTANTIATE_TEST_CASE_P(
  TestTriu, TestTrix,
  testing::Values(
    // Triu
    TrixParams{{3, 4, 5}, kFloat32, {true, 0}, false}, TrixParams{{3, 4, 5}, kFloat32, {true, 1}, false},
    TrixParams{{3, 4, 5}, kFloat32, {true, 5}, false}, TrixParams{{3, 4, 5}, kFloat32, {true, -1}, false},
    TrixParams{{3, 4, 5}, kFloat32, {true, -6}, false}, TrixParams{{3, 4, 5}, kFloat32, {false, 0}, false},
    TrixParams{{-1, 4, -1}, kFloat32, {true, 0}, false}, TrixParams{{-2}, kFloat32, {true, 0}, false}));

INSTANTIATE_TEST_CASE_P(
  TestTril, TestTrix,
  testing::Values(
    // Tril
    TrixParams{{3, 4, 5}, kFloat32, {true, 0}, true}, TrixParams{{3, 4, 5}, kFloat32, {true, 1}, true},
    TrixParams{{3, 4, 5}, kFloat32, {true, 5}, true}, TrixParams{{3, 4, 5}, kFloat32, {true, -1}, true},
    TrixParams{{3, 4, 5}, kFloat32, {true, -6}, true}, TrixParams{{3, 4, 5}, kFloat32, {false, 0}, true},
    TrixParams{{-1, 4, -1}, kFloat32, {true, 0}, true}, TrixParams{{-2}, kFloat32, {true, 0}, true}));
}  // namespace ops
}  // namespace mindspore
