/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "common/common_test.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "infer/ops_func_impl/inplace_index_put.h"

namespace mindspore {
namespace ops {
struct InplaceIndexPutOpParamShape {
  ShapeVector input_shape;
  std::vector<ShapeVector> indices_shapes;
  ShapeVector values_shape;
  ValuePtr accaccumulate;
  ShapeVector output_shape;
};

struct InplaceIndexPutOpParamType {
  TypePtr input_type;
  TypePtr indices_type;
  TypePtr values_type;
  TypePtr accaccumulate_type;
  TypePtr output_type;
};
class TestInplaceIndexPutSimpleInfer
    : public TestOps,
      public testing::WithParamInterface<std::tuple<InplaceIndexPutOpParamShape, InplaceIndexPutOpParamType>> {};

TEST_P(TestInplaceIndexPutSimpleInfer, simple_infer) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto input = std::make_shared<tensor::BaseTensor>(dtype_param.input_type->type_id(), shape_param.input_shape);
  std::vector<ValuePtr> indices;
  for (auto indice_shape : shape_param.indices_shapes) {
    auto tmp_tensor = std::make_shared<tensor::BaseTensor>(dtype_param.indices_type->type_id(), indice_shape);
    indices.push_back(tmp_tensor);
  }
  auto values = std::make_shared<tensor::BaseTensor>(dtype_param.values_type->type_id(), shape_param.values_shape);
  auto accaccumulate = shape_param.accaccumulate;

  ValuePtrList input_values;
  input_values.push_back(std::move(input));
  input_values.push_back(std::make_shared<ValueTuple>(indices));
  input_values.push_back(std::move(values));
  input_values.push_back(std::move(accaccumulate));

  InplaceIndexPutFuncImpl inplace_index_put_func_impl;
  auto prim = std::make_shared<Primitive>("InplaceIndexPut");
  auto expect_shape = ShapeArray{shape_param.output_shape};
  auto expect_type = TypePtrList{dtype_param.output_type};

  auto output_shape = inplace_index_put_func_impl.InferShape(prim, input_values);
  auto output_type = inplace_index_put_func_impl.InferType(prim, input_values);

  ShapeCompare(output_shape, expect_shape);
  TypeCompare(output_type, expect_type);
}

auto InplaceIndexPutOpSimpleInferShapeTestCases = testing::ValuesIn({
  InplaceIndexPutOpParamShape{{4, 2, 3}, {{2, 2}, {1, 2}}, {2}, CreateScalar(false), {4, 2, 3}},
  InplaceIndexPutOpParamShape{{2, 4, 3}, {{2, 2, 2}, {2, 2}}, {3}, CreateScalar(false), {2, 4, 3}},
  InplaceIndexPutOpParamShape{{10, 4, 2}, {{2, 3}, {3, 1, 1}, {3}}, {1}, CreateScalar(true), {10, 4, 2}},
});

auto InplaceIndexPutOpTypeTestCases =
  testing::ValuesIn({InplaceIndexPutOpParamType{kBool, kInt64, kBool, kBool, kBool},
                     InplaceIndexPutOpParamType{kFloat16, kInt64, kFloat16, kBool, kFloat16},
                     InplaceIndexPutOpParamType{kFloat32, kInt64, kFloat32, kBool, kFloat32},
                     InplaceIndexPutOpParamType{kFloat64, kInt64, kFloat64, kBool, kFloat64},
                     InplaceIndexPutOpParamType{kUInt8, kInt64, kUInt8, kBool, kUInt8},
                     InplaceIndexPutOpParamType{kInt8, kInt64, kInt8, kBool, kInt8},
                     InplaceIndexPutOpParamType{kInt16, kInt64, kInt16, kBool, kInt16},
                     InplaceIndexPutOpParamType{kInt32, kInt64, kInt32, kBool, kInt32},
                     InplaceIndexPutOpParamType{kInt64, kInt64, kInt64, kBool, kInt64},
                     InplaceIndexPutOpParamType{kBFloat16, kInt64, kBFloat16, kBool, kBFloat16}});

INSTANTIATE_TEST_CASE_P(TestInplaceIndexPutSimpleInfer, TestInplaceIndexPutSimpleInfer,
                        testing::Combine(InplaceIndexPutOpSimpleInferShapeTestCases, InplaceIndexPutOpTypeTestCases));

}  // namespace ops
}  // namespace mindspore
