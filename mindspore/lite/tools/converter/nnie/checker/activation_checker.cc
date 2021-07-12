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

#include "checker/activation_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool ActivationChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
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
  if (input_shape.size() == 4 && input_w > kMaxInputW) {
    return false;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto value_ptr = primitive_c->GetAttr(ops::kActivationType);
  auto value_data = GetValue<int64_t>(value_ptr);
  if (value_data != mindspore::ActivationType::RELU && value_data != mindspore::ActivationType::SIGMOID &&
      value_data != mindspore::ActivationType::TANH && value_data != mindspore::ActivationType::LEAKY_RELU) {
    MS_LOG(WARNING) << "Not supported activation type: " << value_data << ", will turn it to custom op";
    return false;
  }
  return true;
}

OpCheckerRegistrar g_ActivationChecker("Activation", new ActivationChecker());
}  // namespace lite
}  // namespace mindspore
