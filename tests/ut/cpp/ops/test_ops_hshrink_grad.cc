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
#include "ops/grad/hshrink_grad.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {
struct HShrinkGradParams {
  float lambd;
  ShapeVector gradients_shape;
  TypePtr gradients_type;
  ShapeVector features_shape;
  TypePtr features_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestHShrinkGrad : public TestOps, public testing::WithParamInterface<HShrinkGradParams> {};

TEST_P(TestHShrinkGrad, hshrink_grad_dyn_shape) {
  const auto &param = GetParam();
  auto gradients = std::make_shared<abstract::AbstractTensor>(param.gradients_type, param.gradients_shape);
  auto features = std::make_shared<abstract::AbstractTensor>(param.features_type, param.features_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(gradients, nullptr);
  ASSERT_NE(features, nullptr);
  auto prim = std::make_shared<Primitive>(kNameHShrinkGrad);
  ASSERT_NE(prim, nullptr);
  prim->set_attr("lambd", MakeValue<float>(param.lambd));
  auto hshrink_grad = std::make_shared<HShrinkGrad>();
  hshrink_grad->Init();
  auto out_abstract = HShrinkGradInfer(nullptr, prim, {gradients, features});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestHShrinkGrad, TestHShrinkGrad,
                        testing::Values(
                          HShrinkGradParams{
                            0.5,
                            {1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                            {-1, -1},
                            kFloat16,
                          },
                          HShrinkGradParams{
                            0.5,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                          },
                          HShrinkGradParams{
                            0.5,
                            {3, -1},
                            kFloat32,
                            {3, 1},
                            kFloat32,
                            {3, -1},
                            kFloat32,
                          },
                          HShrinkGradParams{
                            0.5,
                            {2, 3},
                            kFloat16,
                            {2, 3},
                            kFloat16,
                            {2, 3},
                            kFloat16,
                          },
                          HShrinkGradParams{
                            0.5,
                            {-1, -1, 1},
                            kFloat32,
                            {2, -1, 1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                          },
                          HShrinkGradParams{
                            0.5,
                            {2, 1, 1, -1},
                            kFloat16,
                            {2, 1, 1, -1},
                            kFloat16,
                            {2, 1, 1, -1},
                            kFloat16,
                          },
                          HShrinkGradParams{
                            0.5,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                          },
                          HShrinkGradParams{
                            0.5,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                          },
                          HShrinkGradParams{
                            0.5,
                            {-1},
                            kFloat32,
                            {-1},
                            kFloat32,
                            {-1},
                            kFloat32,
                          }));
}  // namespace ops
}  // namespace mindspore
