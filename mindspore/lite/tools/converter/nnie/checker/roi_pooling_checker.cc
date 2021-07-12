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

#include "checker/roi_pooling_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool ROIPoolingChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  int64_t input_h, input_w, input_c;
  if (GetTensorChannel(input_shape, format, &input_c) != RET_OK) {
    MS_LOG(ERROR) << "get tensor input_c failed";
    return false;
  }
  if (GetWidth(input_shape, format, &input_h) != RET_OK) {
    MS_LOG(ERROR) << "get input_h failed";
    return false;
  }
  if (GetWidth(input_shape, format, &input_w) != RET_OK) {
    MS_LOG(ERROR) << "get input_w failed";
    return false;
  }
  if (input_shape.size() == 4 && input_w > kMaxInputW) {
    return false;
  }
  if (2048.0 / input_w / (input_c / 16.0 / 16.0) < 2.0) {
    return false;
  }
  if (input_w * input_h > 32768) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_ROIPoolingChecker("ROIPooling", new ROIPoolingChecker());
}  // namespace lite
}  // namespace mindspore
