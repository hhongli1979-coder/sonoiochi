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

#include "split.h"
namespace mindspore {
int Split::GetNumberSplit() const { return this->primitive->value_as_Split()->numberSplit(); }
int Split::GetSplitDim() const { return this->primitive->value_as_Split()->splitDim(); }
std::vector<int> Split::GetSizeSplits() const { return this->primitive->value_as_Split()->sizeSplits(); }
void Split::SetNumberSplit(int number_split) {}
void Split::SetSizeSplits(const std::vector<int> &size_splits) {}
void Split::SetSplitDim(int split_dim) {}
}  // namespace mindspore