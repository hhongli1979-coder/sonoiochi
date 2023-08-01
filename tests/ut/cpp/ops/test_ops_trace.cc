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
#include <memory>
#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ops/trace.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace ops {
struct TraceParams {
  ShapeVector x_shape;
  TypePtr x_type;
};

class TestTrace : public TestOps, public testing::WithParamInterface<TraceParams> {};

TEST_P(TestTrace, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);

  auto expect = std::make_shared<abstract::AbstractTensor>(param.x_type, ShapeVector{});
  ASSERT_NE(expect, nullptr);

  auto prim = std::make_shared<Primitive>(kNameTrace);
  auto out_abstract = opt::CppInferShapeAndType(prim, {x});
  ASSERT_NE(out_abstract, nullptr);

  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestTrace, TestTrace,
                        testing::Values(TraceParams{{3, 3}, kInt32}, TraceParams{{3, 3}, kFloat32},
                                        TraceParams{{3, 5}, kFloat32}, TraceParams{{2, 1}, kFloat32},
                                        TraceParams{{-1, -1}, kFloat32}, TraceParams{{-2}, kFloat32}));
}  // namespace ops
}  // namespace mindspore
