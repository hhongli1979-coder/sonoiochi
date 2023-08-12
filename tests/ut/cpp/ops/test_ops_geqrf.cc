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
#include "ops/geqrf.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct GeqrfParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y_shape;
  TypePtr y_type;
  ShapeVector tau_shape;
  TypePtr tau_type;
};

class TestGeqrf : public TestOps, public testing::WithParamInterface<GeqrfParams> {};

TEST_P(TestGeqrf, geqrf_dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  auto tau = std::make_shared<abstract::AbstractTensor>(param.tau_type, param.tau_shape);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(y, nullptr);
  ASSERT_NE(tau, nullptr);
  auto expect = std::make_shared<abstract::AbstractTuple>(abstract::AbstractBasePtrList{y, tau});
  ASSERT_NE(expect, nullptr);
  auto prim = std::make_shared<Primitive>(kNameGeqrf);
  ASSERT_NE(prim, nullptr);
  auto out_abstract = GeqrfInfer(nullptr, prim, {x});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGeqrf, TestGeqrf,
                        testing::Values(
                          GeqrfParams{
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                            {-2},
                            kFloat32,
                          },
                          GeqrfParams{
                            {-1, 2, 4},
                            kFloat64,
                            {-1, 2, 4},
                            kFloat64,
                            {-1, 2},
                            kFloat64,
                          },
                          GeqrfParams{
                            {5, 3, -1, 2, 1},
                            kComplex64,
                            {5, 3, -1, 2, 1},
                            kComplex64,
                            {5, 3, -1, 1},
                            kComplex64,
                          },
                          GeqrfParams{
                            {5, 3, -1, -1, 1, 4, 7, 4},
                            kComplex128,
                            {5, 3, -1, -1, 1, 4, 7, 4},
                            kComplex128,
                            {5, 3, -1, -1, 1, 4, 4},
                            kComplex128,
                          },
                          GeqrfParams{
                            {2, 3, 5},
                            kFloat64,
                            {2, 3, 5},
                            kFloat64,
                            {2, 3},
                            kFloat64,
                          },
                          GeqrfParams{
                            {2, -1, -1, 5},
                            kFloat32,
                            {2, -1, -1, 5},
                            kFloat32,
                            {2, -1, -1},
                            kFloat32,
                          },
                          GeqrfParams{
                            {2, -1},
                            kFloat32,
                            {2, -1},
                            kFloat32,
                            {-1},
                            kFloat32,
                          }));
}  // namespace ops
}  // namespace mindspore
