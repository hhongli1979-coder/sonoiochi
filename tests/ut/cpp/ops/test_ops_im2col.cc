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
#include "ir/primitive.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "abstract/dshape.h"
#include "ops/ops_func_impl/im2col.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {

struct Im2ColShape {
  ShapeVector x_shape;
  ValuePtr ksizes;
  ValuePtr strides;
  ValuePtr dilations;
  ValuePtr pads;
  ShapeVector out_shape;
};
struct Im2ColType {
  TypePtr x_type;
  TypePtr out_type;
};

class TestIm2Col : public TestOps, public testing::WithParamInterface<std::tuple<Im2ColShape, Im2ColType>> {};

TEST_P(TestIm2Col, im2col_dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  Im2ColFuncImpl im2col_func_impl;
  auto prim = std::make_shared<Primitive>("Im2Col");
  auto x = std::make_shared<abstract::AbstractTensor>(dtype_param.x_type, shape_param.x_shape);
  auto ksizes = shape_param.ksizes->ToAbstract();
  auto strides = shape_param.strides->ToAbstract();
  auto dilations = shape_param.dilations->ToAbstract();
  auto pads = shape_param.pads->ToAbstract();

  auto expect_shape = std::make_shared<abstract::TensorShape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_type);

  auto out_shape = im2col_func_impl.InferShape(prim, {x, ksizes, strides, dilations, pads});
  ASSERT_TRUE(*out_shape == *expect_shape);
}

auto Im2ColOpShapeTestCases = testing::ValuesIn({
  /* static */
  Im2ColShape{
    {8, 7, 6, 5}, CreateTupleInt({4}), CreateTupleInt({3}), CreateTupleInt({2, 2}), CreateTupleInt({1}), {8, 7, 16, 1}},
  /* dynamic shape */
  Im2ColShape{{-1, -1, 6, 5},
              CreateTupleInt({4}),
              CreateTupleInt({3}),
              CreateTupleInt({2, 2}),
              CreateTupleInt({1}),
              {-1, -1, 16, 1}},
  Im2ColShape{{-1, -1, -1, 5},
              CreateTupleInt({4}),
              CreateTupleInt({3}),
              CreateTupleInt({2, 2}),
              CreateTupleInt({1}),
              {-1, -1, 16, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({-1, -1}),
              CreateTupleInt({3}),
              CreateTupleInt({2}),
              CreateTupleInt({1, 1}),
              {8, 7, -1, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreatePyIntList({-1}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({2}),
              CreateTupleInt({1, 1}),
              {8, 7, -1, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({4, 5}),
              CreateTupleInt({-1, 3}),
              CreateTupleInt({2, 2}),
              CreateTupleInt({1, 2}),
              {8, 7, 20, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({4, 4}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({-1, 2}),
              CreateTupleInt({1, 1}),
              {8, 7, 16, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({3, 4}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({2, 2}),
              CreatePyIntList({-1}),
              {8, 7, 16, -1}},
  Im2ColShape{{4, -1, 16, 32},
              CreateTupleInt({-1, 2}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              {4, -1, -1, -1}},
  Im2ColShape{{16, -1, -1, -1},
              CreatePyIntList({-1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              {16, -1, -1, -1}},
  Im2ColShape{{-1, -1, 16, 32},
              CreatePyIntList({-1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              {-1, -1, -1, -1}},
  Im2ColShape{{5, -1, 16, 32},
              CreateTupleInt({2}),
              CreateTupleInt({1}),
              CreateTupleInt({1, -1}),
              CreateTupleInt({1, 1}),
              {5, -1, 4, -1}},
  Im2ColShape{{-1, -1, 16, 32},
              CreateTupleInt({2, 2}),
              CreateTupleInt({1}),
              CreateTupleInt({1}),
              CreateTupleInt({-1, -1}),
              {-1, -1, 4, -1}},
  Im2ColShape{{5, -1, 4, 32},
              CreateTupleInt({2}),
              CreateTupleInt({1, -1}),
              CreateTupleInt({1}),
              CreateTupleInt({1, 2}),
              {5, -1, 4, -1}},
  Im2ColShape{{-1, 3, 16, 32},
              CreateTupleInt({2, 2}),
              CreatePyIntList({-1}),
              CreateTupleInt({1, 1}),
              CreatePyIntList({-1}),
              {-1, 3, 4, -1}},
  Im2ColShape{{-1, -1, 16, 32},
              CreateTupleInt({2, 2}),
              CreatePyIntList({-1}),
              CreateTupleInt({1, 1}),
              CreatePyIntList({-1}),
              {-1, -1, 4, -1}},
  Im2ColShape{{8, 7, -1, -1},
              CreateTupleInt({3, 4}),
              CreateTupleInt({-1, 3}),
              CreateTupleInt({2, 2}),
              CreateTupleInt({1, 1}),
              {8, 7, 12, -1}},
  Im2ColShape{{8, -1, -1, -1},
              CreateTupleInt({3, 4}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({-1, 2}),
              CreateTupleInt({1, 1}),
              {8, -1, 12, -1}},
  Im2ColShape{{-1, -1, -1, -1},
              CreateTupleInt({3, 4}),
              CreatePyIntList({-1}),
              CreateTupleInt({2}),
              CreateTupleInt({-1, 1}),
              {-1, -1, 12, -1}},
  Im2ColShape{{-1, -1, -1, -1},
              CreateTupleInt({3, 4}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({2, 2}),
              CreatePyIntList({-1}),
              {-1, -1, 12, -1}},
  /* dynamic rank */
  Im2ColShape{
    {-2}, CreateTupleInt({4}), CreateTupleInt({3}), CreateTupleInt({2, 2}), CreateTupleInt({1}), {-1, -1, 16, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreatePyIntList({-2}),
              CreateTupleInt({3}),
              CreateTupleInt({2, 2}),
              CreateTupleInt({1, 1}),
              {8, 7, -1, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({4, 4}),
              CreatePyIntList({-2}),
              CreateTupleInt({2, 3}),
              CreateTupleInt({1, 1}),
              {8, 7, 16, -1}},
  Im2ColShape{{8, 7, 6, 5},
              CreateTupleInt({3, 4}),
              CreateTupleInt({3, 3}),
              CreateTupleInt({2, 2}),
              CreatePyIntList({-2}),
              {8, 7, 16, -1}},
  Im2ColShape{{-1, -1, 16, 32},
              CreatePyIntList({-2}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              CreateTupleInt({1, 1}),
              {-1, -1, -1, -1}},
});

auto Im2ColOpTypeTestCases = testing::ValuesIn({
  Im2ColType{kInt16, kInt16},
  Im2ColType{kFloat32, kFloat32},
});

INSTANTIATE_TEST_CASE_P(TestIm2Col, TestIm2Col, testing::Combine(Im2ColOpShapeTestCases, Im2ColOpTypeTestCases));
}  // namespace ops
}  // namespace mindspore
