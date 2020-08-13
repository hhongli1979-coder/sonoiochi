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

#include "deconv2d.h"
namespace mindspore {

int DeConv2D::PadUp() const { return this->pad_u_; }
int DeConv2D::PadDown() const { return this->pad_d_; }
int DeConv2D::PadLeft() const { return this->pad_l_; }
int DeConv2D::PadRight() const { return this->pad_r_; }

int DeConv2D::GetKernelW() const { return this->primitive->value_as_DeConv2D()->kernelW(); }
int DeConv2D::GetKernelH() const { return this->primitive->value_as_DeConv2D()->kernelH(); }
int DeConv2D::GetGroup() const { return this->primitive->value_as_DeConv2D()->group(); }
int DeConv2D::GetStrideW() const { return this->primitive->value_as_DeConv2D()->strideW(); }
int DeConv2D::GetStrideH() const { return this->primitive->value_as_DeConv2D()->strideH(); }
int DeConv2D::GetPadRight() const { return this->primitive->value_as_DeConv2D()->padRight(); }
int DeConv2D::GetPadLeft() const { return this->primitive->value_as_DeConv2D()->padLeft(); }
int DeConv2D::GetPadDown() const { return this->primitive->value_as_DeConv2D()->padDown(); }
int DeConv2D::GetPadUp() const { return this->primitive->value_as_DeConv2D()->padUp(); }
int DeConv2D::GetDilateH() const { return this->primitive->value_as_DeConv2D()->dilateH(); }
int DeConv2D::GetDilateW() const { return this->primitive->value_as_DeConv2D()->dilateW(); }
int DeConv2D::GetChanelIn() const { return this->primitive->value_as_DeConv2D()->channelIn(); }
int DeConv2D::GetChanelOut() const { return this->primitive->value_as_DeConv2D()->channelOut(); }
bool DeConv2D::GetHasBias() const { return this->primitive->value_as_DeConv2D()->hasBias(); }
int DeConv2D::GetPadMode() const { return this->primitive->value_as_DeConv2D()->padMode(); }
int DeConv2D::GetActivationType() const { return this->primitive->value_as_DeConv2D()->activationType(); }
int DeConv2D::GetFormat() const { return this->primitive->value_as_DeConv2D()->format(); }

void DeConv2D::SetKernelW(int kernel_w) {}
void DeConv2D::SetKernelH(int kernel_h) {}
void DeConv2D::SetGroup(int group) {}
void DeConv2D::SetStrideW(int stride_w) {}
void DeConv2D::SetStrideH(int stride_j) {}
void DeConv2D::SetPadRight(int pad_right) {}
void DeConv2D::SetPadLeft(int pad_left) {}
void DeConv2D::SetPadDown(int pad_down) {}
void DeConv2D::SetPadUp(int pad_up) {}
void DeConv2D::SetDilateH(int dilate_h) {}
void DeConv2D::SetDilateW(int dilate_w) {}
void DeConv2D::SetChanelIn(int chanel_in) {}
void DeConv2D::SetChanelOut(int chanel_out) {}
void DeConv2D::SetHasBias(bool has_bias) {}
void DeConv2D::SetPadMode(int pad_mode) {}
void DeConv2D::SetActivationType(int activation_type) {}
void DeConv2D::SetFormat(int format) {}
}  // namespace mindspore