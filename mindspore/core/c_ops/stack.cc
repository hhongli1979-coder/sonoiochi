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

#include "c_ops/stack.h"

namespace mindspore {
void Stack::set_axis(const std::vector<int64_t> &axis) { AddAttr(kAxis, MakeValue(axis)); }
std::vector<int64_t> Stack::get_axis() const {
  auto value_ptr = this->GetAttr(kAxis);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
void Stack::set_n(const int64_t &n) { AddAttr(kN, MakeValue(n)); }
int64_t Stack::get_n() const {
  auto value_ptr = this->GetAttr(kN);
  return GetValue<int64_t>(value_ptr);
}
void Stack::set_is_scale(const std::vector<int64_t> &is_scale) { AddAttr(kIsScale, MakeValue(is_scale)); }
std::vector<int64_t> Stack::get_is_scale() const {
  auto value_ptr = this->GetAttr(kIsScale);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
void Stack::Init(const std::vector<int64_t> &axis, const int64_t &n, const std::vector<int64_t> &is_scale) {
  this->set_axis(axis);
  this->set_n(n);
  this->set_is_scale(is_scale);
}
REGISTER_PRIMITIVE_C(kNameStack, Stack);
}  // namespace mindspore
