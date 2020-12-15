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

#include "c_ops/elu.h"

namespace mindspore {
void Elu::Init(const float alpha) { this->set_alpha(alpha); }

void Elu::set_alpha(const float alpha) {
  AddAttr(kAlpha, MakeValue(CheckAndConvertUtils::CheckValue(kAlpha, alpha, kEqual, (float)1.0, name())));
}

float Elu::get_alpha() const {
  auto value_ptr = this->GetAttr(kAlpha);
  return GetValue<float>(value_ptr);
}
REGISTER_PRIMITIVE_C(kNameElu, Elu);
}  // namespace mindspore
