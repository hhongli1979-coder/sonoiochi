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

#include "checker/common_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
bool CommonChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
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
  return true;
}

OpCheckerRegistrar g_AbsChecker("Abs", new CommonChecker());
OpCheckerRegistrar g_AddFusionChecker("AddFusion", new CommonChecker());
OpCheckerRegistrar g_BiasAddChecker("BiasAdd", new CommonChecker());
OpCheckerRegistrar g_DivFusionChecker("DivFusion", new CommonChecker());
OpCheckerRegistrar g_EluChecker("Elu", new CommonChecker());
OpCheckerRegistrar g_FusedBatchNormChecker("FusedBatchNorm", new CommonChecker());
OpCheckerRegistrar g_L2NormChecker("L2NormalizeFusion", new CommonChecker());
OpCheckerRegistrar g_NormalizeChecker("Normalize", new CommonChecker());
OpCheckerRegistrar g_MulFusionChecker("MulFusion", new CommonChecker());
OpCheckerRegistrar g_PreluChecker("PReLUFusion", new CommonChecker());
OpCheckerRegistrar g_SubFusionChecker("SubFusion", new CommonChecker());
OpCheckerRegistrar g_UpsampleChecker("Upsample", new CommonChecker());
}  // namespace lite
}  // namespace mindspore
