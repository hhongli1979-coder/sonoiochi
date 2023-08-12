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
#include "ops/grad/gelu_grad.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct GeLUGradParams {
  ShapeVector dy_shape;
  TypePtr dy_type;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y_shape;
  TypePtr y_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestGeLUGrad : public TestOps, public testing::WithParamInterface<GeLUGradParams> {};

TEST_P(TestGeLUGrad, gelu_grad_dyn_shape) {
  const auto &param = GetParam();
  auto dy = std::make_shared<abstract::AbstractTensor>(param.dy_type, param.dy_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(dy, nullptr);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(y, nullptr);
  auto prim = std::make_shared<Primitive>(kNameGeLUGrad);
  auto out_abstract = GeLUGradInfer(nullptr, prim, {dy, x, y});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGeLUGrad, TestGeLUGrad,
                        testing::Values(
                          GeLUGradParams{
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                          },
                          GeLUGradParams{
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                          },
                          GeLUGradParams{
                            {3, -1},
                            kFloat64,
                            {3, -1},
                            kFloat64,
                            {3, -1},
                            kFloat64,
                            {3, -1},
                            kFloat64,
                          },
                          GeLUGradParams{
                            {2, 3},
                            kFloat16,
                            {2, 3},
                            kFloat16,
                            {2, 3},
                            kFloat16,
                            {2, 3},
                            kFloat16,
                          },
                          GeLUGradParams{
                            {-1, -1, 1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                          },
                          GeLUGradParams{
                            {2, 1, 1, -1},
                            kFloat64,
                            {2, 1, 1, -1},
                            kFloat64,
                            {2, 1, 1, -1},
                            kFloat64,
                            {2, 1, 1, -1},
                            kFloat64,
                          },
                          GeLUGradParams{
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                          },
                          GeLUGradParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                          },
                          GeLUGradParams{
                            {-1},
                            kFloat16,
                            {-1},
                            kFloat16,
                            {-1},
                            kFloat16,
                            {-1},
                            kFloat16,
                          }));
}  // namespace ops
}  // namespace mindspore
