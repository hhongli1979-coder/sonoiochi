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

#include "tools/converter/nnie/checker/softmax_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool SoftmaxChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto axis_ptr = primitive_c->GetAttr(ops::kAxis);
  if (axis_ptr != nullptr) {
    auto axis_data = GetValue<std::vector<int64_t>>(axis_ptr);
    auto axis = axis_data[0];
    if (axis != 1 && axis != 2 && axis != 3) {
      return false;
    }
    if (axis == 1) {
      if (input_shape.size() == 2 && input_shape.back() > 65536) {
        return false;
      } else if (input_shape.size() == 4 && input_shape[1] > 4096) {
        return false;
      }
    } else if (axis == 3 && input_shape.back() > 4096) {
      return false;
    }
  }
  return true;
}

OpCheckerRegistrar g_SoftmaxChecker("Softmax", new SoftmaxChecker());
}  // namespace lite
}  // namespace mindspore