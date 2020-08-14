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

#include "slice.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int SliceOp::GetFormat() const { return this->primitive->value.AsSlice()->format; }
std::vector<int> SliceOp::GetBegin() const { return this->primitive->value.AsSlice()->begin; }
std::vector<int> SliceOp::GetSize() const { return this->primitive->value.AsSlice()->size; }

void SliceOp::SetFormat(int format) { this->primitive->value.AsSlice()->format = format; }
void SliceOp::SetBegin(const std::vector<int> &begin) { this->primitive->value.AsSlice()->begin = begin; }
void SliceOp::SetSize(const std::vector<int> &size) { this->primitive->value.AsSlice()->size = size; }

#else

int SliceOp::GetFormat() const { return this->primitive->value_as_Slice()->format(); }
std::vector<int> SliceOp::GetBegin() const {
  auto fb_vector = this->primitive->value_as_Slice()->begin();
  return std::vector<int>(fb_vector->begin(), fb_vector->end());
}
std::vector<int> SliceOp::GetSize() const {
  auto fb_vector = this->primitive->value_as_Slice()->size();
  return std::vector<int>(fb_vector->begin(), fb_vector->end());
}

void SliceOp::SetFormat(int format) {}
void SliceOp::SetBegin(const std::vector<int> &begin) {}
void SliceOp::SetSize(const std::vector<int> &size) {}
#endif
}  // namespace mindspore
