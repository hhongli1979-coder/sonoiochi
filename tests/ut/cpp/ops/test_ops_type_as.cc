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

#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ops/test_value_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "mindspore/ops/op_def/op_name.h"
#include "infer/ops_func_impl/type_as.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace ops {
struct TypeAsParams {
  ShapeVector x_shape;
  TypePtr x_dtype;
  ShapeVector y_shape;
  TypePtr y_dtype;
};

class TestTypeAs : public TestOps, public testing::WithParamInterface<TypeAsParams> {};

TEST_P(TestTypeAs, dyn_shape) {
  const auto &param = GetParam();
  auto type_as_func_impl = std::make_shared<TypeAsFuncImpl>();
  auto prim = std::make_shared<Primitive>("TypeAs");

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_dtype, param.x_shape);
  ASSERT_NE(x, nullptr);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_dtype, param.y_shape);
  auto expect = std::make_shared<abstract::AbstractTensor>(param.y_dtype, param.x_shape);

  auto out_dtype = type_as_func_impl->InferType(prim, {x, y});
  ASSERT_TRUE(*out_dtype == *expect->GetType());
  auto out_shape = type_as_func_impl->InferShape(prim, {x, y});
  ASSERT_TRUE(*out_shape == *expect->GetShape());
}

INSTANTIATE_TEST_CASE_P(TestTypeAs, TestTypeAs,
                        testing::Values(TypeAsParams{{6, 8}, kInt32, {6, 8}, kFloat64},
                                        TypeAsParams{{-1, 8}, kFloat64, {-1, 8}, kFloat16},
                                        TypeAsParams{{6, -1}, kFloat32, {6, -1}, kComplex128},
                                        TypeAsParams{{-1, -1}, kFloat64, {-1, -1}, kInt8}));
}  // namespace ops
}  // namespace mindspore
