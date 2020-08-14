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

#include "reshape.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int Reshape::GetFormat() const { return this->primitive->value.AsReshape()->format; }
std::vector<long> Reshape::GetShape() const { return this->primitive->value.AsReshape()->shape; }

void Reshape::SetFormat(int format) { this->primitive->value.AsReshape()->format = format; }
void Reshape::SetShape(const std::vector<long> &shape) { this->primitive->value.AsReshape()->shape = shape; }

#else

int Reshape::GetFormat() const { return this->primitive->value_as_Reshape()->format(); }
std::vector<long> Reshape::GetShape() const {
  auto fb_vector = this->primitive->value_as_Reshape()->shape();
  return std::vector<long>(fb_vector->begin(), fb_vector->end());
}

void Reshape::SetFormat(int format) {}
void Reshape::SetShape(const std::vector<long> &shape) {}
#endif
}  // namespace mindspore
