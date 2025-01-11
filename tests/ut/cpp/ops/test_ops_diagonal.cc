/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/diagonal.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct DiagonalShape {
  ShapeVector input_x_shape;
  ValuePtr offset;
  ValuePtr dim1;
  ValuePtr dim2;
  ShapeVector output_shape;
};

struct DiagonalDtype {
  TypePtr input_x_dtype;
  TypePtr output_dtype;
};

class TestDiagonal : public TestOps, public testing::WithParamInterface<std::tuple<DiagonalShape, DiagonalDtype>> {};

TEST_P(TestDiagonal, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  DiagonalFuncImpl diagonal_func_impl;
  auto prim = std::make_shared<Primitive>("Diagonal");

  auto input_x = std::make_shared<abstract::AbstractTensor>(dtype_param.input_x_dtype, shape_param.input_x_shape);
  auto expect_shape = std::make_shared<abstract::Shape>(shape_param.output_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.output_dtype);

  auto out_shape = diagonal_func_impl.InferShape(
    prim, {input_x, shape_param.offset->ToAbstract(), shape_param.dim1->ToAbstract(), shape_param.dim2->ToAbstract()});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_dtype = diagonal_func_impl.InferType(
    prim, {input_x, shape_param.offset->ToAbstract(), shape_param.dim1->ToAbstract(), shape_param.dim2->ToAbstract()});
  ASSERT_TRUE(*out_shape == *expect_shape);
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

auto DiagonalDynTestCase = testing::ValuesIn({
  /* static */
  DiagonalShape{{2, 5, 3, 2}, CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), CreateScalar<int64_t>(2), {2, 2, 3}},
  DiagonalShape{{2, 3, 4}, CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), CreateScalar<int64_t>(2), {2, 3}},
  DiagonalShape{{2, 4}, CreateScalar<int64_t>(0), CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), {2}},
  /* dynamic shape */
  DiagonalShape{{-1, -1, -1}, CreateScalar<int64_t>(0), CreateScalar<int64_t>(1), CreateScalar<int64_t>(2), {-1, -1}},
});

auto DiagonalOpTypeCases = testing::ValuesIn({
  DiagonalDtype{kInt32, kInt32},
  DiagonalDtype{kInt64, kInt64},
  DiagonalDtype{kFloat32, kFloat32},
  DiagonalDtype{kFloat32, kFloat32},
  DiagonalDtype{kComplex64, kComplex64},
  DiagonalDtype{kComplex128, kComplex128},
});

INSTANTIATE_TEST_CASE_P(TestDiagonal, TestDiagonal, testing::Combine(DiagonalDynTestCase, DiagonalOpTypeCases));
}  // namespace ops
}  // namespace mindspore
