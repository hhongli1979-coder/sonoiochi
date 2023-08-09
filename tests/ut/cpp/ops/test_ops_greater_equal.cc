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
#include "ops/greater_equal.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"

namespace mindspore {
namespace ops {

struct GreaterEqualParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector y_shape;
  TypePtr y_type;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestGreaterEqual : public TestOps, public testing::WithParamInterface<GreaterEqualParams> {};

TEST_P(TestGreaterEqual, greater_equal_dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(x, nullptr);
  ASSERT_NE(y, nullptr);
  auto prim = std::make_shared<Primitive>(kNameGreaterEqual);
  auto out_abstract = GreaterEqualInfer(nullptr, prim, {x, y});
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestGreaterEqual, TestGreaterEqual,
                        testing::Values(
                          GreaterEqualParams{
                            {-1, -1},
                            kInt8,
                            {2, 3},
                            kInt8,
                            {2, 3},
                            kBool,
                          },
                          GreaterEqualParams{
                            {-2},
                            kInt16,
                            {-1, 3},
                            kInt16,
                            {-2},
                            kBool,
                          },
                          GreaterEqualParams{
                            {3, -1},
                            kInt32,
                            {-2},
                            kInt32,
                            {-2},
                            kBool,
                          },
                          GreaterEqualParams{
                            {-1, -1},
                            kInt64,
                            {2, 3},
                            kInt64,
                            {2, 3},
                            kBool,
                          },
                          GreaterEqualParams{
                            {-1, -1},
                            kUInt8,
                            {1, 3},
                            kUInt8,
                            {-1, 3},
                            kBool,
                          },
                          GreaterEqualParams{
                            {1, 1, -1},
                            kUInt16,
                            {-1, -1, 1},
                            kUInt16,
                            {-1, -1, -1},
                            kBool,
                          },
                          GreaterEqualParams{
                            {2, 1, 1, -1},
                            kUInt32,
                            {-1, -1, 1},
                            kUInt32,
                            {2, -1, -1, -1},
                            kBool,
                          },
                          GreaterEqualParams{
                            {5, 3, -1},
                            kUInt64,
                            {3, -1, -1, 2},
                            kUInt64,
                            {3, 5, 3, 2},
                            kBool,
                          },
                          GreaterEqualParams{
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kFloat16,
                            {5, -1, -1, -1},
                            kFloat16,
                            {3, -1, 4, -1, 5, 9, 3, 1},
                            kBool,
                          },
                          GreaterEqualParams{
                            {-1},
                            kFloat32,
                            {1},
                            kFloat32,
                            {-1},
                            kBool,
                          },
                          GreaterEqualParams{
                            {4, 1, -1, 9},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9},
                            kFloat64,
                            {3, -1, 4, -1, 5, 9},
                            kBool,
                          },
                          GreaterEqualParams{
                            {4, 4, 3, 2},
                            kBool,
                            {1, 4, 3, 2},
                            kBool,
                            {4, 4, 3, 2},
                            kBool,
                          }));
}  // namespace ops
}  // namespace mindspore
