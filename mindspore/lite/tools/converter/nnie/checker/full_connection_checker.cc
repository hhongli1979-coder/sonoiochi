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

#include "tools/converter/nnie/checker/full_connection_checker.h"
#include "tools/converter/nnie/checker/op_checker.h"
#include "tools/converter/nnie/utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
bool FullConnectionChecker::Check(CNodePtr op) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto input_w = input_shape.back();
  MS_LOG(DEBUG) << "FullConnection/MatMul: input_shape is : " << input_shape << ", input_w is " << input_w;
  if (input_w > 4096) {
    return false;
  }

  if (op->inputs().size() < 3) {
    MS_LOG(ERROR) << "FullConnection should has 2 inputs, but is " << op->inputs().size() - 1;
    return false;
  }
  std::vector<int64_t> weight_shape;
  if (GetAnfNodeShape(op->input(2), weight_shape) != RET_OK) {
    MS_LOG(ERROR) << "get weight shape failed";
    return false;
  }
  auto num_output = weight_shape.back();
  MS_LOG(DEBUG) << "weight_shape is : " << weight_shape << ", num_output is " << num_output;
  if (input_w > 32768) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_FullConnectionChecker("FullConnection", new FullConnectionChecker());  // InnerProduct
OpCheckerRegistrar g_MatMulChecker("MatMul", new FullConnectionChecker());
}  // namespace lite
}  // namespace mindspore