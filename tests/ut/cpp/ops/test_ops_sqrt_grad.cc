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
#include "ops/grad/sqrt_grad.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct SqrtGradParams {
  ShapeVector y_shape;
  TypePtr y_type;
  ShapeVector dy_shape;
  TypePtr dy_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestSqrtGrad : public TestOps, public testing::WithParamInterface<SqrtGradParams> {};

TEST_P(TestSqrtGrad, Sqrt_grad_dyn_shape) {
  const auto &param = GetParam();
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  auto dy = std::make_shared<abstract::AbstractTensor>(param.dy_type, param.dy_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(y, nullptr);
  ASSERT_NE(dy, nullptr);
  auto prim = std::make_shared<Primitive>(kNameSqrtGrad);
  auto out_abstract = SqrtGradInfer(nullptr, prim, {y, dy});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestSqrtGrad, TestSqrtGrad,
                        testing::Values(
                          SqrtGradParams{
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                          },
                          SqrtGradParams{
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                          },
                          SqrtGradParams{
                            {3, -1},
                            kFloat64,
                            {3, -1},
                            kFloat64,
                            {3, -1},
                            kFloat64,
                          },
                          SqrtGradParams{
                            {2, 3},
                            kComplex64,
                            {2, 3},
                            kComplex64,
                            {2, 3},
                            kComplex64,
                          },
                          SqrtGradParams{
                            {-1, -1, 1},
                            kFloat16,
                            {-1, -1, 1},
                            kFloat16,
                            {-1, -1, 1},
                            kFloat16,
                          },
                          SqrtGradParams{
                            {2, 1, 1, -1},
                            kFloat32,
                            {2, 1, 1, -1},
                            kFloat32,
                            {2, 1, 1, -1},
                            kFloat32,
                          },
                          SqrtGradParams{
                            {2, 1, 1, -1, -1},
                            kFloat64,
                            {2, 1, 1, -1, -1},
                            kFloat64,
                            {2, 1, 1, -1, -1},
                            kFloat64,
                          },
                          SqrtGradParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kComplex128,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kComplex128,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kComplex128,
                          },
                          SqrtGradParams{
                            {-1},
                            kFloat32,
                            {-1},
                            kFloat32,
                            {-1},
                            kFloat32,
                          }));
}  // namespace ops
}  // namespace mindspore
