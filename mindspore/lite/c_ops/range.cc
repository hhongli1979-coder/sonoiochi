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

#include "range.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int Range::GetDType() const { return this->primitive->value.AsRange()->dType; }
int Range::GetStart() const { return this->primitive->value.AsRange()->start; }
int Range::GetLimit() const { return this->primitive->value.AsRange()->limit; }
int Range::GetDelta() const { return this->primitive->value.AsRange()->delta; }

void Range::SetDType(int d_type) { this->primitive->value.AsRange()->dType = d_type; }
void Range::SetStart(int start) { this->primitive->value.AsRange()->start = start; }
void Range::SetLimit(int limit) { this->primitive->value.AsRange()->limit = limit; }
void Range::SetDelta(int delta) { this->primitive->value.AsRange()->delta = delta; }

#else

int Range::GetDType() const { return this->primitive->value_as_Range()->dType(); }
int Range::GetStart() const { return this->primitive->value_as_Range()->start(); }
int Range::GetLimit() const { return this->primitive->value_as_Range()->limit(); }
int Range::GetDelta() const { return this->primitive->value_as_Range()->delta(); }

void Range::SetDType(int d_type) {}
void Range::SetStart(int start) {}
void Range::SetLimit(int limit) {}
void Range::SetDelta(int delta) {}
#endif
}  // namespace mindspore
