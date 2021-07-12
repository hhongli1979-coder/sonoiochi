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

#include "checker/log_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool LogChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "There should be at least 2 inputs, but is " << op->inputs().size() - 1;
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
OpCheckerRegistrar g_LogChecker("Log", new LogChecker());
}  // namespace lite
}  // namespace mindspore
