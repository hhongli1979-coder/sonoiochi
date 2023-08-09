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
#include "ops/gcd.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct GcdParams {
  ShapeVector x1_shape;
  TypePtr x1_type;
  ShapeVector x2_shape;
  TypePtr x2_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestGcd : public TestOps, public testing::WithParamInterface<GcdParams> {};

TEST_P(TestGcd, gcd_dyn_shape) {
  const auto &param = GetParam();
  auto x1 = std::make_shared<abstract::AbstractTensor>(param.x1_type, param.x1_shape);
  auto x2 = std::make_shared<abstract::AbstractTensor>(param.x2_type, param.x2_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(x1, nullptr);
  ASSERT_NE(x2, nullptr);
  auto prim = std::make_shared<Primitive>(kNameGcd);
  auto out_abstract = GcdInfer(nullptr, prim, {x1, x2});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGcd, TestGcd,
                        testing::Values(
                          GcdParams{
                            {1, -1},
                            kInt32,
                            {2, 3},
                            kInt32,
                            {2, 3},
                            kInt32,
                          },
                          GcdParams{
                            {-2},
                            kInt32,
                            {-1, 3},
                            kInt32,
                            {-2},
                            kInt32,
                          },
                          GcdParams{
                            {3, -1},
                            kInt32,
                            {-2},
                            kInt32,
                            {-2},
                            kInt32,
                          },
                          GcdParams{
                            {-1, -1},
                            kInt32,
                            {2, 3},
                            kInt32,
                            {2, 3},
                            kInt32,
                          },
                          GcdParams{
                            {-1, -1},
                            kInt32,
                            {1, 3},
                            kInt32,
                            {-1, 3},
                            kInt32,
                          },
                          GcdParams{
                            {1, 1, -1},
                            kInt32,
                            {-1, -1, 1},
                            kInt32,
                            {-1, -1, -1},
                            kInt32,
                          },
                          GcdParams{
                            {2, 1, 1, -1},
                            kInt32,
                            {-1, -1, 1},
                            kInt32,
                            {2, -1, -1, -1},
                            kInt32,
                          },
                          GcdParams{
                            {5, 3, -1},
                            kInt32,
                            {3, -1, -1, 2},
                            kInt32,
                            {3, 5, 3, 2},
                            kInt32,
                          },
                          GcdParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kInt64,
                            {5, -1, -1, -1},
                            kInt64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kInt64,
                          },
                          GcdParams{
                            {-1},
                            kInt64,
                            {1},
                            kInt64,
                            {-1},
                            kInt64,
                          }));
}  // namespace ops
}  // namespace mindspore
