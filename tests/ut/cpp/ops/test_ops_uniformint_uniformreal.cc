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
#include "ops/ops_func_impl/uniform_int.h"
#include "ops/ops_func_impl/uniform_real.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_utils.h"
#include "ops/test_value_utils.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ir/dtype/tensor_type.h"

namespace mindspore {
namespace ops {
using UT::ops::kShapeDimVar;
namespace {
enum class InputType : char { kTuple = 0, kTensor };
enum class OpType : char { kUniformInt = 0, kUniformReal };

abstract::AbstractBasePtr CreateShapeTensor(const ShapeVector &shape, ShapeVector values) {
  if (IsDynamic(shape) || values.empty()) {
    return std::make_shared<abstract::AbstractTensor>(kInt64, shape);
  }

  size_t expect_val_len = shape.empty() ? size_t(1) : LongToSize(shape[0]);
  if (shape.size() > 1 || (expect_val_len != values.size())) {
    MS_EXCEPTION(ValueError) << "Shape(" << shape << ") and Value(" << values << ") are mismatch for a shape tensor!";
  }

  auto tensor_ptr =
    std::make_shared<tensor::Tensor>(kNumberTypeInt64, shape, values.data(), values.size() * sizeof(int64_t));
  ASSERT_NE(tensor_ptr, nullptr);
  return tensor_ptr->ToAbstract();
}

abstract::AbstractBasePtr CreateScalarInt32Tensor(int32_t value) {
  auto tensor_ptr =
    std::make_shared<tensor::Tensor>(kNumberTypeInt32, ShapeVector{}, static_cast<void *>(&value), sizeof(int32_t));
  ASSERT_NE(tensor_ptr, nullptr);
  return tensor_ptr->ToAbstract();
}
}  // namespace
struct UniformParams {
  UniformParams(InputType in_type, const ShapeVector &vec, const ShapeVector &output_shape, OpType tag_op) {
    op_type = tag_op;
    input_type = in_type;
    is_dyn_len = false;
    if (input_type == InputType::kTuple) {
      shape_values = vec;
    } else {
      // Input's type is tensor!
      shape_shape = vec;
    }
    out_shape = output_shape;
  }

  UniformParams(const ShapeVector &shape, const ShapeVector &values, const ShapeVector &output_shape, OpType tag_op) {
    op_type = tag_op;
    input_type = InputType::kTensor;
    is_dyn_len = false;
    // Input's type is tensor!
    shape_values = values;
    shape_shape = shape;
    out_shape = output_shape;
  }

  UniformParams(InputType in_type, const ShapeVector &output_shape, OpType tag_op) {
    op_type = tag_op;
    input_type = in_type;
    is_dyn_len = true;
    out_shape = output_shape;
  }

  OpType op_type;
  InputType input_type;
  bool is_dyn_len;
  ShapeVector shape_values;
  ShapeVector shape_shape;
  ShapeVector out_shape;
};

class TestUniform : public TestOps, public testing::WithParamInterface<UniformParams> {};

TEST_P(TestUniform, dyn_shape) {
  const auto &param = GetParam();

  abstract::AbstractBasePtrList op_inputs;

  abstract::AbstractBasePtr shape;
  if (param.input_type == InputType::kTuple) {
    auto tuple_value = CreateTuple<int64_t>(param.shape_values);
    ASSERT_NE(tuple_value, nullptr);
    auto tuple_input = tuple_value->ToAbstract();
    ASSERT_NE(tuple_input, nullptr);
    if (param.is_dyn_len) {
      tuple_input->CheckAndConvertToDynamicLenSequence();
    }
    shape = tuple_input;
  } else {
    shape = CreateShapeTensor(param.shape_shape, param.shape_values);
  }
  ASSERT_NE(shape, nullptr);
  op_inputs.push_back(shape);

  bool is_uniform_int = (param.op_type == OpType::kUniformInt);
  if (is_uniform_int) {
    auto min_val = CreateScalarInt32Tensor(2);
    ASSERT_NE(min_val, nullptr);
    op_inputs.push_back(min_val);
    auto max_val = CreateScalarInt32Tensor(5);
    ASSERT_NE(max_val, nullptr);
    op_inputs.push_back(max_val);
  }

  auto seed = CreateScalar<int64_t>(0);
  ASSERT_NE(seed, nullptr);
  op_inputs.push_back(seed->ToAbstract());

  auto seed2 = CreateScalar<int64_t>(0);
  ASSERT_NE(seed2, nullptr);
  op_inputs.push_back(seed2->ToAbstract());

  auto expect_shape = std::make_shared<abstract::TensorShape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(is_uniform_int ? kInt32 : kFloat32);
  if (is_uniform_int) {
    DoFuncImplInferAndCompare<UniformIntFuncImpl>("UniformInt", op_inputs, expect_shape, expect_type);
  } else {
    DoFuncImplInferAndCompare<UniformRealFuncImpl>("UniformReal", op_inputs, expect_shape, expect_type);
  }
}

INSTANTIATE_TEST_CASE_P(TestUniformIntGroup, TestUniform,
                        testing::Values(UniformParams{{}, {6}, {6}, OpType::kUniformInt},
                                        UniformParams{{3}, {2, 3, 4}, {2, 3, 4}, OpType::kUniformInt},
                                        UniformParams{InputType::kTuple, {3, 4, 5}, {3, 4, 5}, OpType::kUniformInt},
                                        UniformParams{InputType::kTuple, {-2}, OpType::kUniformInt},
                                        UniformParams{InputType::kTensor, {-2}, {-2}, OpType::kUniformInt},
                                        UniformParams{{}, {}, {-1}, OpType::kUniformInt},
                                        UniformParams{
                                          InputType::kTuple, {2, kShapeDimVar, 4}, {2, -1, 4}, OpType::kUniformInt},
                                        UniformParams{InputType::kTensor, {3}, {-1, -1, -1}, OpType::kUniformInt},
                                        UniformParams{InputType::kTensor, {-1}, {-2}, OpType::kUniformInt}));

INSTANTIATE_TEST_CASE_P(TestUniformRealGroup, TestUniform,
                        testing::Values(UniformParams{{}, {6}, {6}, OpType::kUniformReal},
                                        UniformParams{{3}, {2, 3, 4}, {2, 3, 4}, OpType::kUniformReal},
                                        UniformParams{InputType::kTuple, {3, 4, 5}, {3, 4, 5}, OpType::kUniformReal},
                                        UniformParams{InputType::kTuple, {-2}, OpType::kUniformReal},
                                        UniformParams{InputType::kTensor, {-2}, {-2}, OpType::kUniformReal},
                                        UniformParams{{}, {}, {-1}, OpType::kUniformReal},
                                        UniformParams{
                                          InputType::kTuple, {2, kShapeDimVar, 4}, {2, -1, 4}, OpType::kUniformReal},
                                        UniformParams{InputType::kTensor, {3}, {-1, -1, -1}, OpType::kUniformReal},
                                        UniformParams{InputType::kTensor, {-1}, {-2}, OpType::kUniformReal}));
}  // namespace ops
}  // namespace mindspore
