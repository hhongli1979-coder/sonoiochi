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

#include "tools/converter/nnie/checker/activation_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool ActivationChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto input_w = input_shape.back();
  MS_LOG(DEBUG) << "Activation: input_shape is : " << input_shape << ", input_w is " << input_w;

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto value_ptr = primitive_c->GetAttr(ops::kActivationType);
  auto value_data = GetValue<int64_t>(value_ptr);
  if (value_data == 1) {  // relu
    if (input_w > 4096) {
      return false;
    }
    return true;
  } else if (value_data == 2) {  // sigmoid
    if (input_w > 4096) {
      return false;
    }
    return true;
  } else if (value_data == 10) {  // tanh
    if (input_w > 4096) {
      return false;
    }
    return true;
  } else {
    MS_LOG(ERROR) << "Error Activation type: " << value_data;
    return false;
  }
}

OpCheckerRegistrar g_ActivationChecker("Activation", new ActivationChecker());
}  // namespace lite
}  // namespace mindspore