/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/view/broadcast_to_common.h"
#include "ops/view/dynamic_broadcast_to_strides_calc.h"

namespace {
constexpr size_t kDynamicBroadcastToInputsNum = 2;
}

namespace mindspore::ops {
TensorStorageInfoPtrList DynamicBroadcastToCalc(const PrimitivePtr &prim,
                                                const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != kDynamicBroadcastToInputsNum) {
    return {};
  }

  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);

  auto input_shape = GetValue<std::vector<int64_t>>(inputs[1]);
  if (input_shape.empty()) {
    MS_EXCEPTION(ValueError) << inputs[1];
  }

  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(old_tensor_info);

  return CalcBroadcastToStorageInfo(old_tensor_info, input_shape);
}
REG_VIEW_STRIDES_CALC_FUN(DynamicBroadcastTo, DynamicBroadcastToCalc);
}  // namespace mindspore::ops