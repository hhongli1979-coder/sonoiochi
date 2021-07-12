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

#include "common/nnie_infer_util.h"
#include <iostream>
#include <vector>
#include "utils/log_adapter.h"
#include "include/errorcode.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
namespace mindspore {
namespace nnie {
int CheckCustomInputOutput(const std::vector<mindspore::MSTensor> &inputs,
                           const std::vector<mindspore::MSTensor> &outputs, const schema::Primitive *primitive) {
  if (inputs.empty()) {
    MS_LOG(ERROR) << "Inputs size 0.";
    return RET_ERROR;
  }
  if (outputs.empty()) {
    MS_LOG(ERROR) << "Outputs size 0.";
    return RET_ERROR;
  }
  if (primitive->value_type() != schema::PrimitiveType_Custom) {
    MS_LOG(ERROR) << "Primitive type is not PrimitiveType_Custom.";
    return RET_ERROR;
  }
  return RET_OK;
}

bool IsShapeSame(const mindspore::MSTensor &input_0, const mindspore::MSTensor &input_1) {
  bool is_equal = true;
  if (input_0.Shape().size() != input_1.Shape().size()) {
    return false;
  }
  for (size_t i = 0; i < input_0.Shape().size(); i++) {
    if (input_0.Shape().at(i) != input_1.Shape().at(i)) {
      is_equal = false;
    }
  }
  return is_equal;
}

}  // namespace nnie
}  // namespace mindspore
