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
#include "ops/heaviside.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct HeavisideParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector value_shape;
  TypePtr value_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestHeaviside : public TestOps, public testing::WithParamInterface<HeavisideParams> {};

TEST_P(TestHeaviside, heaviside_dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto value = std::make_shared<abstract::AbstractTensor>(param.value_type, param.value_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(value, nullptr);
  auto prim = std::make_shared<Primitive>(kNameHeaviside);
  auto out_abstract = HeavisideInfer(nullptr, prim, {x, value});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestHeaviside, TestHeaviside,
                        testing::Values(
                          HeavisideParams{
                            {1, -1},
                            kInt8,
                            {2, 3},
                            kInt8,
                            {2, 3},
                            kInt8,
                          },
                          HeavisideParams{
                            {-2},
                            kInt16,
                            {-1, 3},
                            kInt16,
                            {-2},
                            kInt16,
                          },
                          HeavisideParams{
                            {3, -1},
                            kInt32,
                            {-2},
                            kInt32,
                            {-2},
                            kInt32,
                          },
                          HeavisideParams{
                            {-1, -1},
                            kInt64,
                            {2, 3},
                            kInt64,
                            {2, 3},
                            kInt64,
                          },
                          HeavisideParams{
                            {-1, -1},
                            kUInt8,
                            {1, 3},
                            kUInt8,
                            {-1, 3},
                            kUInt8,
                          },
                          HeavisideParams{
                            {1, 1, -1},
                            kUInt16,
                            {-1, -1, 1},
                            kUInt16,
                            {-1, -1, -1},
                            kUInt16,
                          },
                          HeavisideParams{
                            {2, 1, 1, -1},
                            kUInt32,
                            {-1, -1, 1},
                            kUInt32,
                            {2, -1, -1, -1},
                            kUInt32,
                          },
                          HeavisideParams{
                            {5, 3, -1},
                            kUInt64,
                            {3, -1, -1, 2},
                            kUInt64,
                            {3, 5, 3, 2},
                            kUInt64,
                          },
                          HeavisideParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                            {5, -1, -1, -1},
                            kFloat16,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                          },
                          HeavisideParams{
                            {-1},
                            kFloat32,
                            {1},
                            kFloat32,
                            {-1},
                            kFloat32,
                          },
                          HeavisideParams{
                            {4, 1, -1, 9},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9},
                            kFloat64,
                          }));
}  // namespace ops
}  // namespace mindspore
