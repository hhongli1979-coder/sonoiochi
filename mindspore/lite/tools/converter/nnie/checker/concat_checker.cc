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

#include "tools/converter/nnie/checker/concat_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool ConcatChecker::Check(CNodePtr op) {
  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  int64_t axis = 0;
  auto axis_ptr = primitive_c->GetAttr(ops::kAxis);
  if (axis_ptr != nullptr) {
    axis = GetValue<int64_t>(axis_ptr);
    if (axis < -4 or axis > 3) {
      return false;
    }
  }

  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "There should be at least 2 inputs, but is " << op->inputs().size() - 1;
    return false;
  }
  if (op->inputs().size() - 1 > 32) {
    return false;
  }

  std::vector<int64_t> input_shape;
  for (int i = 1; i < op->inputs().size(); i++) {
    auto input = op->inputs().at(i);
    if (GetAnfNodeShape(input, input_shape) != RET_OK) {
      MS_LOG(ERROR) << "get node shape failed";
      return false;
    }
    auto input_w = input_shape.back();
    MS_LOG(DEBUG) << "Concat: input-" << i - 1 << ": input_shape is : " << input_shape << ", input_w is " << input_w;
    if (input_shape.size() == 2 && input_w > UINT_MAX) {
      return false;
    } else if (axis == 1 && input_w > UINT_MAX) {
      return false;
    } else if (axis == 2 && input_w > 16384) {
      return false;
    } else if (axis == 3 && input_w > 4096) {
      return false;
    }
    input_shape.clear();
  }
  return true;
}

OpCheckerRegistrar g_ConcatChecker("Concat", new ConcatChecker());
}  // namespace lite
}  // namespace mindspore