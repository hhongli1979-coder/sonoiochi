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

#include "unstack.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int Unstack::GetNum() const { return this->primitive->value.AsUnstack()->num; }
int Unstack::GetAxis() const { return this->primitive->value.AsUnstack()->axis; }

void Unstack::SetNum(int num) { this->primitive->value.AsUnstack()->num = num; }
void Unstack::SetAxis(int axis) { this->primitive->value.AsUnstack()->axis = axis; }

#else

int Unstack::GetNum() const { return this->primitive->value_as_Unstack()->num(); }
int Unstack::GetAxis() const { return this->primitive->value_as_Unstack()->axis(); }

void Unstack::SetNum(int num) {}
void Unstack::SetAxis(int axis) {}
#endif
}  // namespace mindspore
