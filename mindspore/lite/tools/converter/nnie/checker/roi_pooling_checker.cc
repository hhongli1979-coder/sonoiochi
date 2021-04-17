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

#include "tools/converter/nnie/checker/roi_pooling_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool ROIPoolingChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto input_c = input_shape[1];
  auto input_h = input_shape[2];
  auto input_w = input_shape[3];
  MS_LOG(DEBUG) << "Abs: input_shape is : " << input_shape << ", input_c is " << input_c << ", input_h is " << input_h
                << ", input_w is " << input_w;
  if (input_w > 4096) {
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