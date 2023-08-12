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
#include "ops/ger.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct GerParams {
  ShapeVector x1_shape;
  TypePtr x1_type;
  ShapeVector x2_shape;
  TypePtr x2_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestGer : public TestOps, public testing::WithParamInterface<GerParams> {};

TEST_P(TestGer, ger_dyn_shape) {
  const auto &param = GetParam();
  auto x1 = std::make_shared<abstract::AbstractTensor>(param.x1_type, param.x1_shape);
  auto x2 = std::make_shared<abstract::AbstractTensor>(param.x2_type, param.x2_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(x1, nullptr);
  ASSERT_NE(x2, nullptr);
  auto prim = std::make_shared<Primitive>(kNameGer);
  auto out_abstract = GerInfer(nullptr, prim, {x1, x2});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGer, TestGer,
                        testing::Values(
                          GerParams{
                            {-1},
                            kFloat32,
                            {5},
                            kFloat32,
                            {-1, 5},
                            kFloat32,
                          },
                          GerParams{
                            {-2},
                            kFloat16,
                            {-1},
                            kFloat16,
                            {-2},
                            kFloat16,
                          },
                          GerParams{
                            {3},
                            kFloat64,
                            {-2},
                            kFloat64,
                            {-2},
                            kFloat64,
                          },
                          GerParams{
                            {1},
                            kFloat64,
                            {3},
                            kFloat64,
                            {1, 3},
                            kFloat64,
                          },
                          GerParams{
                            {3},
                            kFloat32,
                            {-1},
                            kFloat32,
                            {3, -1},
                            kFloat32,
                          },
                          GerParams{
                            {1},
                            kFloat16,
                            {1},
                            kFloat16,
                            {1, 1},
                            kFloat16,
                          }));
}  // namespace ops
}  // namespace mindspore
