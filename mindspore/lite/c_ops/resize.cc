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

#include "resize.h"

namespace mindspore {
#ifdef PRIMITIVE_WRITEABLE
int Resize::GetFormat() const { return this->primitive->value.AsResize()->format; }
int Resize::GetMethod() const { return this->primitive->value.AsResize()->method; }
long Resize::GetNewHeight() const { return this->primitive->value.AsResize()->newHeight; }
long Resize::GetNewWidth() const { return this->primitive->value.AsResize()->newWidth; }
bool Resize::GetAlignCorners() const { return this->primitive->value.AsResize()->alignCorners; }
bool Resize::GetPreserveAspectRatio() const { return this->primitive->value.AsResize()->preserveAspectRatio; }

void Resize::SetFormat(int format) { this->primitive->value.AsResize()->format = (schema::Format)format; }
void Resize::SetMethod(int method) { this->primitive->value.AsResize()->method = (schema::ResizeMethod)method; }
void Resize::SetNewHeight(long new_height) { this->primitive->value.AsResize()->newHeight = new_height; }
void Resize::SetNewWidth(long new_width) { this->primitive->value.AsResize()->newWidth = new_width; }
void Resize::SetAlignCorners(bool align_corners) { this->primitive->value.AsResize()->alignCorners = align_corners; }
void Resize::SetPreserveAspectRatio(bool preserve_aspect_ratio) {
  this->primitive->value.AsResize()->preserveAspectRatio = preserve_aspect_ratio;
}

#else

int Resize::GetFormat() const { return this->primitive->value_as_Resize()->format(); }
int Resize::GetMethod() const { return this->primitive->value_as_Resize()->method(); }
long Resize::GetNewHeight() const { return this->primitive->value_as_Resize()->newHeight(); }
long Resize::GetNewWidth() const { return this->primitive->value_as_Resize()->newWidth(); }
bool Resize::GetAlignCorners() const { return this->primitive->value_as_Resize()->alignCorners(); }
bool Resize::GetPreserveAspectRatio() const { return this->primitive->value_as_Resize()->preserveAspectRatio(); }

void Resize::SetFormat(int format) {}
void Resize::SetMethod(int method) {}
void Resize::SetNewHeight(long new_height) {}
void Resize::SetNewWidth(long new_width) {}
void Resize::SetAlignCorners(bool align_corners) {}
void Resize::SetPreserveAspectRatio(bool preserve_aspect_ratio) {}
#endif
}  // namespace mindspore
