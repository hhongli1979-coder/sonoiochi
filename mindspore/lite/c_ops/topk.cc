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

#include "topk.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int TopK::GetK() const { return this->primitive->value.AsTopK()->k; }
bool TopK::GetSorted() const { return this->primitive->value.AsTopK()->sorted; }

void TopK::SetK(int k) { this->primitive->value.AsTopK()->k = k; }
void TopK::SetSorted(bool sorted) { this->primitive->value.AsTopK()->sorted = sorted; }

#else

int TopK::GetK() const { return this->primitive->value_as_TopK()->k(); }
bool TopK::GetSorted() const { return this->primitive->value_as_TopK()->sorted(); }

void TopK::SetK(int k) {}
void TopK::SetSorted(bool sorted) {}
#endif
}  // namespace mindspore
