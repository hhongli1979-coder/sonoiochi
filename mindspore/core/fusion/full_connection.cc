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

#include "c_ops/fusion/full_connection.h"
#include <string>
#include "c_ops/op_utils.h"

namespace mindspore {
void FullConnection::set_hasBias(const bool &hasBias){
  this->AddAttr(kHasBias, MakeValue(hasBias));
}
bool FullConnection::get_hasBias() const{
  auto value_ptr = GetAttr(kHasBias);
  return GetValue<bool>(value_ptr);
}

void FullConnection::set_axis(const int64_t &axis){
  this->AddAttr(kAxis, MakeValue(axis));
}
int64_t FullConnection::get_axis() const{
  auto value_ptr = GetAttr(kAxis);
  return GetValue<int64_t>(value_ptr);
}

void FullConnection::set_useAxis(const bool &useAxis){
  this->AddAttr(kUseAxis, MakeValue(useAxis));
}
bool FullConnection::get_useAxis() const{
  auto value_ptr = GetAttr(kUseAxis);
  return GetValue<bool>(value_ptr);
}

void FullConnection::set_activation_type(const ActivationType activation_type){
  int64_t swi;
  swi = activation_type;
  this->AddAttr(kActivationType, MakeValue(swi));
}
ActivationType FullConnection::get_activation_type() const{
  auto value_ptr = GetAttr(kActivationType);
  return ActivationType(GetValue<int64_t>(value_ptr));
}

}  // namespace mindspore
