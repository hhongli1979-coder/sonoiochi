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
#include <vector>
#include <tuple>
#include "common/common_test.h"
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/primitive.h"
#include "ir/primal_attr.h"
#include "mindapi/base/shape_vector.h"
#include "test_value_utils.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/schur.h"

namespace mindspore {
namespace ops {
struct SchurShape {
  ShapeVector a_shape;
  ShapeVector t_shape;
  ShapeVector u_shape;
};

struct SchurType {
  TypePtr a_type;
  TypePtr t_type;
  TypePtr u_type;
};

class TestSchur : public TestOps, public testing::WithParamInterface<std::tuple<SchurShape, SchurType>> {};

TEST_P(TestSchur, dyn_shape) {
  // prepare
  const auto &shape_param = std::get<0>(GetParam());
  const auto &type_param = std::get<1>(GetParam());

  // input
  SchurFuncImpl schur_func_impl;
  auto primitive = std::make_shared<Primitive>("Schur");
  ASSERT_NE(primitive, nullptr);
  auto a = std::make_shared<abstract::AbstractTensor>(type_param.a_type, shape_param.a_shape);
  ASSERT_NE(a, nullptr);
  std::vector<AbstractBasePtr> input_args = {a};

  // expect output
  std::vector<BaseShapePtr> shapes_list = {std::make_shared<abstract::Shape>(shape_param.t_shape),
                                           std::make_shared<abstract::Shape>(shape_param.u_shape)};
  auto expect_shape = std::make_shared<abstract::TupleShape>(shapes_list);
  ASSERT_NE(expect_shape, nullptr);
  std::vector<TypePtr> types_list = {std::make_shared<TensorType>(type_param.t_type),
                                     std::make_shared<TensorType>(type_param.u_type)};
  auto expect_dtype = std::make_shared<Tuple>(types_list);
  ASSERT_NE(expect_dtype, nullptr);

  // execute
  auto out_shape = schur_func_impl.InferShape(primitive, input_args);
  auto out_dtype = schur_func_impl.InferType(primitive, input_args);

  // verify output
  ASSERT_NE(out_shape, nullptr);
  ASSERT_TRUE(*out_shape == *expect_shape);
  ASSERT_NE(out_dtype, nullptr);
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

auto schur_shape_cases =
  testing::Values(SchurShape{{5, 5}, {5, 5}, {5, 5}}, SchurShape{{-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}},
                  SchurShape{{-2}, {-2}, {-2}});

auto schur_type_cases = testing::ValuesIn({
  SchurType{kFloat32, kFloat32, kFloat32},
  SchurType{kFloat64, kFloat64, kFloat64},
  SchurType{kComplex64, kComplex64, kComplex64},
  SchurType{kComplex128, kComplex128, kComplex128},
});

INSTANTIATE_TEST_CASE_P(TestOpsFuncImpl, TestSchur, testing::Combine(schur_shape_cases, schur_type_cases));

}  // namespace ops
}  // namespace mindspore
