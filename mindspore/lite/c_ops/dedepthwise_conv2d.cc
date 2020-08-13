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

#include "dedepthwise_conv2d.h"
namespace mindspore {
int DeconvDepthwiseConv2D::PadUp() const { return this->pad_u_; }
int DeconvDepthwiseConv2D::PadDown() const { return this->pad_d_; }
int DeconvDepthwiseConv2D::PadLeft() const { return this->pad_l_; }
int DeconvDepthwiseConv2D::PadRight() const { return this->pad_r_; }
int DeconvDepthwiseConv2D::GetKernelW() const { return this->primitive->value_as_DeDepthwiseConv2D()->kernelW(); }
int DeconvDepthwiseConv2D::GetKernelH() const { return this->primitive->value_as_DeDepthwiseConv2D()->kernelH(); }
int DeconvDepthwiseConv2D::GetStrideW() const { return this->primitive->value_as_DeDepthwiseConv2D()->strideW(); }
int DeconvDepthwiseConv2D::GetStrideH() const { return this->primitive->value_as_DeDepthwiseConv2D()->strideH(); }
int DeconvDepthwiseConv2D::GetPadRight() const { return this->primitive->value_as_DeDepthwiseConv2D()->padRight(); }
int DeconvDepthwiseConv2D::GetPadLeft() const { return this->primitive->value_as_DeDepthwiseConv2D()->padLeft(); }
int DeconvDepthwiseConv2D::GetPadDown() const { return this->primitive->value_as_DeDepthwiseConv2D()->padDown(); }
int DeconvDepthwiseConv2D::GetPadUp() const { return this->primitive->value_as_DeDepthwiseConv2D()->padUp(); }
int DeconvDepthwiseConv2D::GetDilateH() const { return this->primitive->value_as_DeDepthwiseConv2D()->dilateH(); }
int DeconvDepthwiseConv2D::GetDilateW() const { return this->primitive->value_as_DeDepthwiseConv2D()->dilateW(); }
int DeconvDepthwiseConv2D::GetChannelIn() const { return this->primitive->value_as_DeDepthwiseConv2D()->channelIn(); }
int DeconvDepthwiseConv2D::GetMultiplier() const { return this->primitive->value_as_DeDepthwiseConv2D()->channelMultiplier(); }
bool DeconvDepthwiseConv2D::GetHasBias() const { return this->primitive->value_as_DeDepthwiseConv2D()->hasBias(); }
int DeconvDepthwiseConv2D::GetPadMode() const { return this->primitive->value_as_DeDepthwiseConv2D()->padMode(); }
int DeconvDepthwiseConv2D::GetActivationType() const { return this->primitive->value_as_DeDepthwiseConv2D()->activationType(); }
int DeconvDepthwiseConv2D::GetFormat() const { return this->primitive->value_as_DeDepthwiseConv2D()->format(); }

void DeconvDepthwiseConv2D::SetKernelW(int kernel_w) {}
void DeconvDepthwiseConv2D::SetKernelH(int kernel_h) {}
void DeconvDepthwiseConv2D::SetStrideW(int stride_w) {}
void DeconvDepthwiseConv2D::SetStrideH(int stride_j) {}
void DeconvDepthwiseConv2D::SetPadRight(int pad_right) {}
void DeconvDepthwiseConv2D::SetPadLeft(int pad_left) {}
void DeconvDepthwiseConv2D::SetPadDown(int pad_down) {}
void DeconvDepthwiseConv2D::SetPadUp(int pad_up) {}
void DeconvDepthwiseConv2D::SetDilateH(int dilate_h) {}
void DeconvDepthwiseConv2D::SetDilateW(int dilate_w) {}
void DeconvDepthwiseConv2D::SetChannelIn(int chanel_in) {}
void DeconvDepthwiseConv2D::SetMultiplier(int multiplier) {}
void DeconvDepthwiseConv2D::SetHasBias(bool has_bias) {}
void DeconvDepthwiseConv2D::SetPadMode(int pad_mode) {}
void DeconvDepthwiseConv2D::SetActivationType(int activation_type) {}
void DeconvDepthwiseConv2D::SetFormat(int format) {}


}  // namespace mindspore