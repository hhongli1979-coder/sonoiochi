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

#include "checker/pow_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool PowFusionChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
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

  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "There should be at least 2 inputs, but is " << op->inputs().size() - 1;
    return false;
  }
  auto y_param_ptr = op->input(2)->cast<ParameterPtr>();
  if (y_param_ptr == nullptr) {
    MS_LOG(ERROR) << "y_param_ptr is nullptr";
    return false;
  }
  auto param_value = std::dynamic_pointer_cast<tensor::Tensor>(y_param_ptr->default_param());
  auto y = static_cast<float *>(param_value->data_c());
  if (*y != -3.0 && *y != -2.0 && *y != -1.0 && *y != -0.5 && *y != 0.5 && *y != 1.0 && *y != 2.0 && *y != 3.0) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_PowFusionChecker("PowFusion", new PowFusionChecker());
}  // namespace lite
}  // namespace mindspore
