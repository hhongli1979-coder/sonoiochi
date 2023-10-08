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
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/diagonal.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DiagonalShapeParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ValuePtr offset;
  ValuePtr dim1;
  ValuePtr dim2;
  ShapeVector y_shape;
  TypePtr y_type;
};

class TestDiagonal : public TestOps, public testing::WithParamInterface<DiagonalShapeParams> {};

TEST_P(TestDiagonal, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto expect_shape = std::make_shared<abstract::Shape>(param.y_shape);
  auto expect_dtype = std::make_shared<TensorType>(param.y_type);

  DiagonalFuncImpl diagonal_func_impl;
  auto prim = std::make_shared<Primitive>("Diagonal");

  auto out_dtype = diagonal_func_impl.InferType(prim, {x, param.offset->ToAbstract(), param.dim1->ToAbstract(), param.dim2->ToAbstract()});
  std::cout << "out_dtype: " << out_dtype->ToString() << "\n";
  std::cout << "expect_type: " << expect_dtype->ToString() << "\n";
  ASSERT_TRUE(*out_dtype == *expect_dtype);
  auto out_shape = diagonal_func_impl.InferShape(prim, {x, param.offset->ToAbstract(), param.dim1->ToAbstract(), param.dim2->ToAbstract()});
  std::cout << "out_shape: " << out_shape->ToString() << "\n";
  std::cout << "expect_shape: " << expect_shape->ToString() << "\n";
  ASSERT_TRUE(*out_shape == *expect_shape);
}

INSTANTIATE_TEST_CASE_P(
  TestDiagonal, TestDiagonal,
  testing::Values(DiagonalShapeParams{{3, 4, 5}, kFloat32, CreateScalar<int64_t>(0), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {5, 3}, kFloat32},
                  DiagonalShapeParams{{3, 4, 5}, kFloat32, CreateScalar<int64_t>(-1), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {5, 2}, kFloat32},
                  DiagonalShapeParams{{3, 4, 5, 6, 7, 8}, kFloat32, CreateScalar<int64_t>(-1), CreateScalar<int64_t>(-3), CreateScalar<int64_t>(1), {3, 5, 7, 8, 4}, kFloat32},
                  DiagonalShapeParams{{3, -1, -1}, kFloat32, CreateScalar<int64_t>(0), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {-1, -1}, kFloat32},
                  DiagonalShapeParams{{3, 4, -1}, kFloat32, CreateScalar<int64_t>(-1), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {-1, 2}, kFloat32},
                  DiagonalShapeParams{{3, -1, 5, 6, -1, 8}, kFloat32, CreateScalar<int64_t>(-1), CreateScalar<int64_t>(-3), CreateScalar<int64_t>(1), {3, 5, -1, 8, -1}, kFloat32},
                  DiagonalShapeParams{{-2}, kFloat32, CreateScalar<int64_t>(0), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {-2}, kFloat32},
                  // offset, dim1, dim2 are unknown scenario
                  DiagonalShapeParams{{3, 4, 5}, kFloat32, CreateScalar<int64_t>(0), CreateScalar(kValueAny), CreateScalar<int64_t>(1), {-1, -1}, kFloat32},
                  DiagonalShapeParams{{3, 4, 5}, kFloat32, CreateScalar(kValueAny), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {-1, -1}, kFloat32},
                  DiagonalShapeParams{{3, 4, 5, 6, 7, 8}, kFloat32, CreateScalar(kValueAny), CreateScalar(kValueAny), CreateScalar<int64_t>(1), {-1, -1, -1, -1, -1}, kFloat32},
                  DiagonalShapeParams{{3, -1, -1}, kFloat32, CreateScalar<int64_t>(0), CreateScalar(kValueAny), CreateScalar<int64_t>(1), {-1, -1}, kFloat32},
                  DiagonalShapeParams{{3, 4, -1}, kFloat32, CreateScalar<int64_t>(-1), CreateScalar<int64_t>(0), CreateScalar(kValueAny), {-1, -1}, kFloat32},
                  DiagonalShapeParams{{3, -1, 5, 6, -1, 8}, kFloat32, CreateScalar(kValueAny), CreateScalar<int64_t>(-3), CreateScalar<int64_t>(1), {-1, -1, -1, -1, -1}, kFloat32},
                  DiagonalShapeParams{{-2}, kFloat32, CreateScalar<int64_t>(0), CreateScalar(kValueAny), CreateScalar<int64_t>(1), {-2}, kFloat32}));
}  // namespace ops
}  // namespace mindspore
