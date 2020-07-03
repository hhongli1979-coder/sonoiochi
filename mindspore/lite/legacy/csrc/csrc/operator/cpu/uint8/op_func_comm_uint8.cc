/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"

namespace mindspore {
namespace predict_c {
Vector<QuantArg*> GetQuantParams(const Vector<mindspore::predict_c::Tensor*>& inputs,
                                                      const Vector<mindspore::predict_c::Tensor*>& outputs) {
  Vector<QuantArg*> ret;
  for (size_t i = 0; i < inputs.size(); i++) {
    auto* inTensor = inputs.at(i);
    MS_ASSERT(inTensor != nullptr);
    auto quantArgs = inTensor->GetQuantParams();
    MS_ASSERT(quantArgs.size() == 1);  // perTensor
    auto quantArgPtr = new QuantArg();
    if (quantArgPtr == nullptr) {
      MS_LOGE("new QuantArg failed");  // caller should check the size of return Vector
      return ret;
    }
    quantArgPtr->scale = quantArgs.front().scale;
    quantArgPtr->zeroPoint = quantArgs.front().zeroPoint;
    ret.emplace_back(quantArgPtr);
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    auto* outTensor = outputs.at(i);
    auto quantArgs = outTensor->GetQuantParams();
    MS_ASSERT(quantArgs.size() == 1);
    auto quantArgPtr = new QuantArg();
    if (quantArgPtr == nullptr) {
      MS_LOGE("new QuantArg failed");
      return ret;
    }
    quantArgPtr->scale = quantArgs.front().scale;
    quantArgPtr->zeroPoint = quantArgs.front().zeroPoint;
    ret.emplace_back(quantArgPtr);
  }
  return ret;
}
}  // namespace predict_c
}  // namespace mindspore