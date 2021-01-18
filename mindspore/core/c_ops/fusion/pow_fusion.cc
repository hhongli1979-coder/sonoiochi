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

#include <string>
#include <algorithm>
#include <memory>
#include <vector>
#include "c_ops/op_utils.h"
#include "c_ops/fusion/pow_fusion.h"

namespace mindspore {
namespace cops {
void PowFusion::Init(const float power, const float scale, const float shift) {
  this->set_power(power);
  this->set_scale(scale);
  this->set_shift(shift);
}

void PowFusion::set_power(const float power) { this->AddAttr(kConstantValue, MakeValue(power)); }

void PowFusion::set_scale(const float scale) { this->AddAttr(kConstantValue, MakeValue(scale)); }

void PowFusion::set_shift(const float shift) { this->AddAttr(kConstantValue, MakeValue(shift)); }

float PowFusion::get_power() const {
  auto value_ptr = GetAttr(kPower);
  return GetValue<float>(value_ptr);
}

float PowFusion::get_scale() const {
  auto value_ptr = GetAttr(kScale);
  return GetValue<float>(value_ptr);
}

float PowFusion::get_shift() const {
  auto value_ptr = GetAttr(kShift);
  return GetValue<float>(value_ptr);
}

REGISTER_PRIMITIVE_C(kNamePowFusion, PowFusion);
}  // namespace cops
}  // namespace mindspore
