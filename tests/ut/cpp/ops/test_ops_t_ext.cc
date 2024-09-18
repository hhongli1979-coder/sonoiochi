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
#include "infer/ops_func_impl/t_ext.h"
#include "ops/test_value_utils.h"
#include "ops/test_ops_cmp_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_name.h"

namespace mindspore {
namespace ops {

struct TExtShape {
  ShapeVector x_shape;
  ShapeVector out_shape;
};
struct TExtType {
  TypePtr x_type;
  TypePtr out_type;
};

class TestTExt : public TestOps, public testing::WithParamInterface<std::tuple<TExtShape, TExtType>> {};

TEST_P(TestTExt, TExt_dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  TExtFuncImpl t_ext_func_impl;
  auto prim = std::make_shared<Primitive>("TExt");
  auto x = std::make_shared<abstract::AbstractTensor>(dtype_param.x_type, shape_param.x_shape);
  auto expect_shape = std::make_shared<abstract::TensorShape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_type);

  auto out_shape = t_ext_func_impl.InferShape(prim, {x});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_dtype = t_ext_func_impl.InferType(prim, {x});
  ASSERT_TRUE(*out_dtype == *expect_dtype);

  // simple infer
  auto x_value = std::make_shared<tensor::Tensor>(dtype_param.x_type->type_id(), shape_param.x_shape);
  auto expect_shape_simple_infer = {shape_param.out_shape};
  auto expect_dtype_simple_infer = {dtype_param.out_type};
  DoFuncImplSimpleInferAndCompare<TExtFuncImpl>(kNameTExt, {x_value}, {expect_shape_simple_infer},
                                                {expect_dtype_simple_infer});
}

auto TExtOpShapeTestCases = testing::ValuesIn({
  TExtShape{{3, 4}, {4, 3}},
  TExtShape{{2, 5}, {5, 2}},
  TExtShape{{3}, {3}},
});

auto TExtOpTypeTestCases = testing::ValuesIn({
  TExtType{kBool, kFloat32},
  TExtType{kUInt8, kFloat32},
  TExtType{kInt8, kFloat32},
  TExtType{kInt16, kFloat32},
  TExtType{kInt32, kFloat32},
  TExtType{kInt64, kFloat32},
  TExtType{kFloat16, kFloat16},
  TExtType{kFloat32, kFloat32},
  TExtType{kFloat64, kFloat64},
  TExtType{kComplex64, kComplex64},
  TExtType{kComplex128, kComplex128},
  TExtType{kBFloat16, kBFloat16},
});

INSTANTIATE_TEST_CASE_P(TestTExt, TestTExt, testing::Combine(TExtOpShapeTestCases, TExtOpTypeTestCases));
}  // namespace ops
}  // namespace mindspore
