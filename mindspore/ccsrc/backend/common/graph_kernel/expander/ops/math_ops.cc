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
#include <algorithm>
#include "backend/common/graph_kernel/expander/base/ir_builder.h"
#include "backend/common/graph_kernel/expander/base/utils.h"

namespace mindspore::graphkernel::expander {

REG_EXPANDER_FUNC("AssignAdd").SetBody(BODYFUNC(ib) {
  if (!CheckAllFormatsSame(ib)) {
    return {};
  }
  const auto &input_param = ib->input(0);
  const auto &input_x = ib->input(1);
  auto next_para = ib->Add(input_param, input_x);
  auto result = ib->Assign(input_param, next_para);
  return {result};
});

REG_EXPANDER_FUNC("AddN").SetBody(BODYFUNC(ib) {
  if (!CheckAllFormatsSame(ib)) {
    return {};
  }
  // Check Inputs
  constexpr size_t min_inputs = 2;
  if (ib->inputs().size() < min_inputs) {
    MS_LOG(INFO) << "For 'AddN', the inputs num should be greater than 1, but got " << ib->inputs().size();
    return {};
  }

  auto result = ib->input(0);
  for (size_t i = 1; i < ib->inputs().size(); ++i) {
    result = ib->Add(result, ib->input(i));
  }
  return {result};
});

REG_EXPANDER_FUNC("EqualCount").SetBody(BODYFUNC(ib) {
  // Check inputs
  auto it = std::find_if(std::begin(ib->inputs()), std::end(ib->inputs()), [](const NodePtr &input) {
    return input->GetDtype() != TypeIdToType(kNumberTypeFloat32) &&
           input->GetDtype() != TypeIdToType(kNumberTypeFloat16) && input->GetDtype() != TypeIdToType(kNumberTypeInt32);
  });
  if (it != std::end(ib->inputs())) {
    MS_LOG(INFO) << "In EqualCount, input's dtype must be float16 or float32 or int32, But input's type is "
                 << (*it)->GetDtype()->ToString();
    return {};
  }
  const auto &input_x = ib->input(0);
  const auto &input_y = ib->input(1);
  if (input_x->GetDtype() != input_y->GetDtype()) {
    MS_LOG(INFO) << "In EqualCount, the inputs data type should be same, But input_x's type is " << input_x->GetDtype()
                 << " input_y's type is " << input_y->GetDtype();
    return {};
  }
  if (input_x->GetShape() != input_y->GetShape()) {
    MS_LOG(INFO) << "In EqualCount, the inputs data shape should be same, But input_x's shape is "
                 << input_x->GetShape() << " input_y's shape is " << input_y->GetShape();
    return {};
  }
  // Expand
  auto dtype = input_x->GetDtype();
  auto eql_val = ib->Equal(input_x, input_y);
  auto cast_val = ib->Cast(eql_val, ib->Value(TypeIdToType(kNumberTypeFloat32)));
  auto shape_size = input_x->GetShape().size();
  std::vector<int64_t> axis(shape_size);
  for (size_t i = 0; i < shape_size; ++i) {
    axis[i] = SizeToLong(i);
  }
  auto result = ib->ReduceSum(cast_val, axis, false);
  result = ib->Reshape(result, ib->Tensor({1}));
  if (result->GetDtype() != dtype) {
    result = ib->Cast(result, ib->Value(dtype));
  }
  return {result};
});
}  // namespace mindspore::graphkernel::expander
