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
#include "ops/ops_func_impl/list_to_tensor.h"
#include "ops/gen_ops_name.h"
#include "ops/op_name.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct ListToTensorParams {
  bool is_input_dyn_len;
  ShapeVector input_shape;
  ValuePtr dtype;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestListToTensor : public TestOps, public testing::WithParamInterface<ListToTensorParams> {};
TEST_P(TestListToTensor, dyn_shape) {
  const auto &param = GetParam();
  AbstractBasePtrList input_list;
  for (auto elem : param.input_shape) {
    auto s_elem = std::make_shared<abstract::AbstractScalar>(elem);
    input_list.push_back(s_elem);
  }
  auto input_abs = std::make_shared<abstract::AbstractList>(input_list);
  if (param.is_input_dyn_len) {
    input_abs->CheckAndConvertToDynamicLenSequence();
  }
  ASSERT_NE(input_abs, nullptr);
  auto dtype_abs = param.dtype->ToAbstract();
  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  ASSERT_NE(expect, nullptr);
  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  DoFuncImplInferAndCompare<ListToTensorFuncImpl>(kNameReLU, {input_abs, dtype_abs}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestListToTensorGroup, TestListToTensor,
  testing::Values(ListToTensorParams{false, {1, 2, 3}, CreatePyInt(kNumberTypeFloat64), {3}, kFloat64},
                  ListToTensorParams{true, {1, 2, 3}, CreatePyInt(kNumberTypeFloat64), {-1}, kFloat64}));
}  // namespace ops
}  // namespace mindspore
