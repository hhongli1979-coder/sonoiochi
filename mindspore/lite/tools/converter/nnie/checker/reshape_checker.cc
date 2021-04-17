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

#include "tools/converter/nnie/checker/reshape_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool ReshapeChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto input_w = input_shape.back();
  MS_LOG(DEBUG) << "Abs: input_shape is : " << input_shape << ", input_w is " << input_w;
  if (input_w > 65535) {
    return false;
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
  auto param_value = std::dynamic_pointer_cast<ParamValueLite>(param_ptr->default_param());
  if (param_value->tensor_size() < 1 || param_value->tensor_size() > 4) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_ReshapeChecker("Reshape", new ReshapeChecker());
}  // namespace lite
}  // namespace mindspore