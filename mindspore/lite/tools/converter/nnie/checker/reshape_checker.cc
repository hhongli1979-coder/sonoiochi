/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "checker/reshape_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool ReshapeChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  int64_t input_w;
  if (GetWidth(input_shape, format, &input_w) != RET_OK) {
    MS_LOG(ERROR) << "get input_w failed";
    return false;
  }
  if (input_shape.size() == 4 && input_w > 65535) {
    return false;
  }

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto shape_ptr = primitive_c->GetAttr("shape");
  if (shape_ptr != nullptr) {
    auto shape_data = GetValue<std::vector<int64_t>>(shape_ptr);
    if (shape_data[0] < 0) {
      std::vector<int64_t> output_shape;
      if (GetAnfNodeShape(op, &output_shape) != RET_OK) {
        MS_LOG(ERROR) << "get node shape failed";
        return false;
      }
      if (output_shape.size() != shape_data.size()) {
        MS_LOG(ERROR) << "reshape node output shape size: " << output_shape.size()
                      << " is not matched with shape attr size: " << shape_data.size();
        return false;
      }
      shape_data[0] = output_shape.at(0);
      primitive_c->AddAttr("shape", MakeValue(shape_data));
    }
  }

  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "There should be at least 2 inputs, but is " << op->inputs().size() - 1;
    return false;
  }
  auto param_ptr = op->input(2)->cast<ParameterPtr>();
  if (param_ptr == nullptr) {
    MS_LOG(ERROR) << "y_param_ptr is nullptr";
    return false;
  }
  auto param_value = std::dynamic_pointer_cast<tensor::Tensor>(param_ptr->default_param());
  if (param_value->DataSize() < 1 || param_value->DataSize() > 4) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_ReshapeChecker("Reshape", new ReshapeChecker());
}  // namespace lite
}  // namespace mindspore
