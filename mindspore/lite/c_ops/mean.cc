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

#include "mean.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
std::vector<int> Mean::GetAxis() const { return this->primitive->value.AsMean()->axis; }
bool Mean::GetKeepDims() const { return this->primitive->value.AsMean()->keepDims; }

void Mean::SetAxis(const std::vector<int> &axis) { this->primitive->value.AsMean()->axis = axis; }
void Mean::SetKeepDims(bool keep_dims) { this->primitive->value.AsMean()->keepDims = keep_dims; }

#else

std::vector<int> Mean::GetAxis() const {
  auto fb_vector = this->primitive->value_as_Mean()->axis();
  return std::vector<int>(fb_vector->begin(), fb_vector->end());
}
bool Mean::GetKeepDims() const { return this->primitive->value_as_Mean()->keepDims(); }

void Mean::SetAxis(const std::vector<int> &axis) {}
void Mean::SetKeepDims(bool keep_dims) {}
#endif
}  // namespace mindspore
