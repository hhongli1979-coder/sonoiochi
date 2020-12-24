/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "c_ops/grad/dropout_grad.h"
#include "c_ops/op_utils.h"

namespace mindspore {
void DropoutGrad::Init(const float keep_prob) {
  set_keep_prob(keep_prob);
}

void DropoutGrad::set_keep_prob(const float keep_prob) {
  CheckAndConvertUtils::CheckInRange(kKeepProb, keep_prob, kIncludeRight, {0, 1}, this->name());
  this->AddAttr(kKeepProb, MakeValue(keep_prob)); }

float DropoutGrad::get_keep_prob() const {
  auto value_ptr = GetAttr(kKeepProb);
  return GetValue<float>(value_ptr);
}

REGISTER_PRIMITIVE_C(kNameDropoutGrad, DropoutGrad);
}  // namespace mindspore
