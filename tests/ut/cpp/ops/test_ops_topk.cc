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
#include "ops/ops_func_impl/topk.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

namespace mindspore::ops {
namespace {
constexpr int64_t kAnyValueFlag = -100;
}
struct TopKParams {
  ShapeVector x_shape;
  TypePtr x_type;
  int64_t k_value;
  bool sorted;
  ShapeVector out_shape;
};

class TestTopK : public TestOps, public testing::WithParamInterface<TopKParams> {};

TEST_P(TestTopK, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);
  auto k = std::make_shared<abstract::AbstractScalar>(param.k_value);
  ASSERT_NE(k, nullptr);
  auto sorted = std::make_shared<abstract::AbstractScalar>(param.sorted);
  ASSERT_NE(sorted, nullptr);

  abstract::BaseShapePtrList out_shapes = {std::make_shared<abstract::TensorShape>(param.out_shape),
                                           std::make_shared<abstract::TensorShape>(param.out_shape)};
  auto expect_shape = std::make_shared<abstract::TupleShape>(out_shapes);
  std::vector<TensorTypePtr> out_types = {std::make_shared<TensorType>(param.x_type),
                                          std::make_shared<TensorType>(kInt32)};
  auto expect_type = std::make_shared<Tuple>(out_types);
  DoFuncImplInferAndCompare<TopKFuncImpl>("TopK", abstract::AbstractBasePtrList{x, k, sorted}, expect_shape,
                                          expect_type);
}

INSTANTIATE_TEST_CASE_P(TestTopK, TestTopK,
                        testing::Values(TopKParams{{2, 3, 4}, kFloat32, 2, true, {2, 3, 2}},
                                        TopKParams{{2, 3, 4}, kFloat32, 2, false, {2, 3, 2}},
                                        TopKParams{{2, 3, 4}, kFloat16, 2, false, {2, 3, 2}},
                                        TopKParams{{}, kFloat32, 1, true, {}},
                                        TopKParams{{}, kFloat32, kAnyValueFlag, true, {}},
                                        TopKParams{{-1, 3, 4}, kFloat32, 2, true, {-1, 3, 2}},
                                        TopKParams{{-2}, kFloat32, 2, true, {-2}},
                                        TopKParams{{-2}, kFloat32, kAnyValueFlag, true, {-2}},
                                        TopKParams{{2, 3, 4}, kFloat32, kAnyValueFlag, true, {2, 3, -1}},
                                        TopKParams{{2, -1, 4}, kFloat32, kAnyValueFlag, true, {2, -1, -1}},
                                        TopKParams{{2, -1, -1}, kFloat32, 3, true, {2, -1, 3}}));
}  // namespace mindspore::ops
