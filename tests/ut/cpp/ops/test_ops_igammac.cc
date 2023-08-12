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
#include "ops/igammac.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct IgammacParams {
  ShapeVector a_shape;
  TypePtr a_type;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestIgammac : public TestOps, public testing::WithParamInterface<IgammacParams> {};

TEST_P(TestIgammac, igammac_dyn_shape) {
  const auto &param = GetParam();
  auto a = std::make_shared<abstract::AbstractTensor>(param.a_type, param.a_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(x, nullptr);
  auto prim = std::make_shared<Primitive>(kNameIgammac);
  auto out_abstract = IgammacInfer(nullptr, prim, {a, x});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestIgammac, TestIgammac,
                        testing::Values(
                          IgammacParams{
                            {-1, -1},
                            kFloat32,
                            {2, 3},
                            kFloat32,
                            {2, 3},
                            kFloat32,
                          },
                          IgammacParams{
                            {-2},
                            kFloat64,
                            {-1, 3},
                            kFloat64,
                            {-2},
                            kFloat64,
                          },
                          IgammacParams{
                            {3, -1},
                            kFloat64,
                            {-2},
                            kFloat64,
                            {-2},
                            kFloat64,
                          },
                          IgammacParams{
                            {-1, -1},
                            kFloat32,
                            {2, 3},
                            kFloat32,
                            {2, 3},
                            kFloat32,
                          },
                          IgammacParams{
                            {-1, -1},
                            kFloat32,
                            {1, 3},
                            kFloat32,
                            {-1, 3},
                            kFloat32,
                          },
                          IgammacParams{
                            {1, 1, -1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                            {-1, -1, -1},
                            kFloat32,
                          },
                          IgammacParams{
                            {2, 1, 1, -1},
                            kFloat32,
                            {-1, -1, 1},
                            kFloat32,
                            {2, -1, -1, -1},
                            kFloat32,
                          },
                          IgammacParams{
                            {5, 3, -1},
                            kFloat32,
                            {3, -1, -1, 2},
                            kFloat32,
                            {3, 5, 3, 2},
                            kFloat32,
                          },
                          IgammacParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                            {5, -1, -1, -1},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                          },
                          IgammacParams{
                            {-1},
                            kFloat64,
                            {1},
                            kFloat64,
                            {-1},
                            kFloat64,
                          }));
}  // namespace ops
}  // namespace mindspore
