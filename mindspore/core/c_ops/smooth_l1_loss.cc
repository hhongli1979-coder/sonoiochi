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

#include "c_ops/smooth_l1_loss.h"
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
void SmoothL1Loss::Init(const float beta) {
  this->set_beta(beta);

}

void SmoothL1Loss::set_beta(const float beta) { 
  this->AddAttr(kBeta, MakeValue(beta)); 
  CheckAndConvertUtils::CheckValue(kBeta, beta, kLessThan, (float)0.0, name());
}

float SmoothL1Loss::get_beta() const {
  auto value_ptr = GetAttr(kBeta);
  return GetValue<float>(value_ptr);
}

REGISTER_PRIMITIVE_C(kNameSmoothL1Loss, SmoothL1Loss);
}  // namespace mindspore