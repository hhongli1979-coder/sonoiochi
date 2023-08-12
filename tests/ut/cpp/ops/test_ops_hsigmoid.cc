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
#include "ops/hsigmoid.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct HSigmoidParams {
  ShapeVector input_x_shape;
  TypePtr input_x_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestHSigmoid : public TestOps, public testing::WithParamInterface<HSigmoidParams> {};

TEST_P(TestHSigmoid, hsigmoid_input_xn_shape) {
  const auto &param = GetParam();
  auto input_x = std::make_shared<abstract::AbstractTensor>(param.input_x_type, param.input_x_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(input_x, nullptr);
  auto prim = std::make_shared<Primitive>(kNameHSigmoid);
  auto out_abstract = HSigmoidInfer(nullptr, prim, {input_x});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestHSigmoid, TestHSigmoid,
                        testing::Values(
                          HSigmoidParams{
                            {-1, -1},
                            kInt8,
                            {-1, -1},
                            kInt8,
                          },
                          HSigmoidParams{
                            {-2},
                            kInt16,
                            {-2},
                            kInt16,
                          },
                          HSigmoidParams{
                            {3, -1},
                            kInt32,
                            {3, -1},
                            kInt32,
                          },
                          HSigmoidParams{
                            {2, 3},
                            kInt64,
                            {2, 3},
                            kInt64,
                          },
                          HSigmoidParams{
                            {-1, -1, 1},
                            kFloat16,
                            {-1, -1, 1},
                            kFloat16,
                          },
                          HSigmoidParams{
                            {2, 1, 1, -1},
                            kFloat32,
                            {2, 1, 1, -1},
                            kFloat32,
                          },
                          HSigmoidParams{
                            {2, 1, 1, -1, -1},
                            kFloat32,
                            {2, 1, 1, -1, -1},
                            kFloat32,
                          },
                          HSigmoidParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat64,
                          },
                          HSigmoidParams{
                            {-1},
                            kFloat16,
                            {-1},
                            kFloat16,
                          }));
}  // namespace ops
}  // namespace mindspore
