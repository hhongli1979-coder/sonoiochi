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

#include "tools/converter/nnie/checker/lstm_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool LSTMChecker::Check(CNodePtr op) {
  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto num_layers_ptr = primitive_c->GetAttr(ops::kNumLayers);
  if (num_layers_ptr != nullptr) {
    auto num_layers_data = GetValue<int64_t>(num_layers_ptr);
    if (num_layers_data < 1 || num_layers_data > 5456) {
      return false;
    }
  }
  return true;
}

OpCheckerRegistrar g_LSTMChecker("LSTM", new LSTMChecker());
}  // namespace lite
}  // namespace mindspore