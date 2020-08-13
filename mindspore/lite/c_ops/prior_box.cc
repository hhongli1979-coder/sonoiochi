/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License"){return this->primitive->value_as_PriorBox()-}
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

#include "prior_box.h"
namespace mindspore {
std::vector<int> PriorBox::GetMinSizes() const { return this->primitive->value_as_PriorBox()->min_sizes(); }
std::vector<int> PriorBox::GetMaxSizes() const { return this->primitive->value_as_PriorBox()->max_sizes(); }
std::vector<float> PriorBox::GetAspectRatios() const { return this->primitive->value_as_PriorBox()->aspect_ratios(); }
std::vector<float> PriorBox::GetVariances() const { return this->primitive->value_as_PriorBox()->variances(); }
int PriorBox::GetImageSizeW() const { return this->primitive->value_as_PriorBox()->image_size_w(); }
int PriorBox::GetImageSizeH() const { return this->primitive->value_as_PriorBox()->image_size_h(); }
float PriorBox::GetStepW() const { return this->primitive->value_as_PriorBox()->step_w(); }
float PriorBox::GetStepH() const { return this->primitive->value_as_PriorBox()->step_h(); }
bool PriorBox::GetClip() const { return this->primitive->value_as_PriorBox()->clip(); }
bool PriorBox::GetFlip() const { return this->primitive->value_as_PriorBox()->flip(); }
float PriorBox::GetOffset() const { return this->primitive->value_as_PriorBox()->offset(); }

void PriorBox::SetMinSizes(const std::vector<int> &min_sizes) {}
void PriorBox::SetMaxSizes(const std::vector<int> &max_sizes) {}
void PriorBox::SetAspectRatios(const std::vector<float> &aspect_ratios) {}
void PriorBox::SetVariances(const std::vector<float> &variances) {}
void PriorBox::SetImageSizeW(int image_size_w) {}
void PriorBox::SetImageSizeH(int image_size_h) {}
void PriorBox::SetStepW(float step_w) {}
void PriorBox::SetStepH(float step_h) {}
void PriorBox::SetClip(bool clip) {}
void PriorBox::SetFlip(bool flip) {}
void PriorBox::SetOffset(float offset) {}
}  // namespace mindspore