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

#include "tools/converter/nnie/checker/reduce_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool ReduceChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto input_w = input_shape.back();
  MS_LOG(DEBUG) << "ReduceFusion: input_shape is : " << input_shape << ", input_w is " << input_w;
  if (input_w > 4096) {
    return false;
  }

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto mode_ptr = primitive_c->GetAttr(ops::kMode);
  if (mode_ptr != nullptr) {
    auto mode_data = GetValue<int64_t>(mode_ptr);
    if (mode_data != 0 && mode_data != 4 && mode_data != 5 && mode_data != 6) {
      return false;
    }
  }
  return true;
}

OpCheckerRegistrar g_ReduceChecker("ReduceFusion", new ReduceChecker());
}  // namespace lite
}  // namespace mindspore