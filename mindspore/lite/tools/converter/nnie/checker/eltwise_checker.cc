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

#include "checker/eltwise_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool EltwiseChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto mode_ptr = primitive_c->GetAttr(ops::kMode);
  if (mode_ptr != nullptr) {
    auto mode_data = GetValue<int64_t>(mode_ptr);
    if (mode_data == 3) {  // only prod(0), sum(1), max(2) is supported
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
  for (size_t i = 1; i < op->inputs().size(); i++) {
    auto input = op->inputs().at(i);
    if (GetAnfNodeShape(input, &input_shape) != RET_OK) {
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
    input_shape.clear();
  }
  return true;
}

OpCheckerRegistrar g_EltwiseChecker("Eltwise", new EltwiseChecker());
}  // namespace lite
}  // namespace mindspore
