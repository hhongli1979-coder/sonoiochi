/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "stack.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int Stack::GetAxis() const { return this->primitive->value.AsStack()->axis; }
int Stack::GetN() const { return this->primitive->value.AsStack()->n; }
std::vector<int> Stack::GetIsScale() const { return this->primitive->value.AsStack()->isScale; }

void Stack::SetAxis(int axis) { this->primitive->value.AsStack()->axis = axis; }
void Stack::SetN(int n) { this->primitive->value.AsStack()->n = n; }
void Stack::SetIsScale(const std::vector<int> &is_scale) { this->primitive->value.AsStack()->isScale = is_scale; }

#else

int Stack::GetAxis() const { return this->primitive->value_as_Stack()->axis(); }
int Stack::GetN() const { return this->primitive->value_as_Stack()->n(); }
std::vector<int> Stack::GetIsScale() const {
  auto fb_vector = this->primitive->value_as_Stack()->isScale();
  return std::vector<int>(fb_vector->begin(), fb_vector->end());
}

void Stack::SetAxis(int axis) {}
void Stack::SetN(int n) {}
void Stack::SetIsScale(const std::vector<int> &is_scale) {}
#endif
}  // namespace mindspore
