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
#include "ops/ops_func_impl/unique.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
struct UniqueParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector out_indices_shape;
  ShapeVector out_indices_type;
};

class TestUnique : public TestOps, public testing::WithParamInterface<UniqueParams> {};

TEST_P(TestUnique, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);

  abstract::BaseShapePtrList input_shapes = {
    std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeDimAny}),
    std::make_shared<abstract::Shape>(param.x_shape)};
  auto expect_shape = std::make_shared<abstract::TupleShape>(input_shapes);
  std::vector<TypePtr> input_types = {param.x_type, param.out_indices_type};
  auto expect_type = std::make_shared<Tuple>(input_types);
  DoFuncImplInferAndCompare<UniqueFuncImpl>("Unique", abstract::AbstractBasePtrList{x}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestUnique, TestUnique,
  testing::Values(UniqueParams{{-1}, kFloat32, {-1}, kInt32}, UniqueParams{{-2}, kFloat32, {-2}, kInt32},
                  UniqueParams{{3}, kFloat32, {3}, kInt32}, UniqueParams{{-1}, kInt64, {-1}, kInt64},
                  UniqueParams{{-2}, kInt64, {-2}, kInt64}, UniqueParams{{3}, kInt64, {3}, kInt64}));
}  // namespace ops
}  // namespace mindspore
