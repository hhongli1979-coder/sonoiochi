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

#include "ops/ops_func_impl/fill.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "ops/auto_generate/gen_ops_name.h"
#include "ops/test_ops_cmp_utils.h"

namespace mindspore {
namespace ops {
struct FillShapeParam {
  bool is_shape_tensor;
  bool is_value_tensor;
  ValuePtr shape_value;
  ValuePtr value_scalar;
  TypePtr output_dtype;
  ShapeVector output_shape;
};

class TestFillV2 : public TestOps, public testing::WithParamInterface<FillShapeParam> {};

TEST_P(TestFillV2, fill_v2_dyn_shape) {
  const auto param = GetParam();
  auto shape_list = param.shape_value->cast<ValueListPtr>();
  ASSERT_NE(shape_list, nullptr);
  auto shape_dim = shape_list->size();
  abstract::AbstractBasePtr in_shape = nullptr;
  if (param.is_shape_tensor) {
    if (shape_dim == 0) {
      ShapeVector tensor_shape{-2};
      in_shape = std::make_shared<abstract::AbstractTensor>(kInt32, tensor_shape);
    } else {
      std::vector<int> shape_data{};
      for (size_t i = 0; i < shape_dim; i++) {
        auto value_ptr = (*shape_list)[i];
        ASSERT_NE(value_ptr, nullptr);
        auto scalar_val = value_ptr->cast<Int32ImmPtr>();
        ASSERT_NE(scalar_val, nullptr);
        shape_data.emplace_back(scalar_val->value());
      }
      auto shape_tensor = std::make_shared<tensor::Tensor>(shape_data, kInt32);
      in_shape = shape_tensor->ToAbstract();
    }
  } else {
    in_shape = param.shape_value->ToAbstract();
    if (shape_dim == 0) {
      in_shape->CheckAndConvertToDynamicLenSequence();
    }
  }
  auto in_value = param.value_scalar->ToAbstract();
  auto expect_shape = std::make_shared<abstract::Shape>(param.output_shape);
  auto expect_type = std::make_shared<TensorType>(param.output_dtype);

  DoFuncImplInferAndCompare<FillV2FuncImpl>(kNameFillV2, {in_shape, in_value}, expect_shape, expect_type);
}

auto fill_test_cases = testing::Values(
  FillShapeParam{true, true, CreatePyIntTuple({4, 2, 5}), std::make_shared<tensor::Tensor>((float)1.0), kFloat32, {4, 2, 5}},
  FillShapeParam{false, false, CreatePyIntTuple({4, 5}), CreateScalar((int)1.0), kInt32, {4, 5}},
  FillShapeParam{true, false, CreatePyIntTuple({2, 2, 3}), CreateScalar((int64_t)1.0), kInt64, {2, 2, 3}},
  FillShapeParam{false, false, CreatePyIntTuple({kValueAny, 2, 3}), CreateScalar((float64_t)1.0), kFloat64, {-1, 2, 3}},
  FillShapeParam{true, true, CreatePyIntTuple({}), CreateScalar((int64_t)2.0), kInt64, {-2}},
  FillShapeParam{false, false, CreatePyIntTuple({}), CreateScalar((int64_t)2.0), kFloat32, {-2}}));

INSTANTIATE_TEST_CASE_P(TestFillV2, TestFillV2, fill_test_cases);
}  // namespace ops
}  // namespace mindspore
