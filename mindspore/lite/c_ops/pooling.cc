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

#include "pooling.h"
namespace mindspore {
int Pooling::PadUp() const { return this->pad_u_; }
int Pooling::PadDown() const { return this->pad_d_; }
int Pooling::PadLeft() const { return this->pad_l_; }
int Pooling::PadRight() const { return this->pad_r_; }

int Pooling::GetFormat() const { return this->primitive->value_as_Pooling()->format(); }
int Pooling::GetPoolingMode() const { return this->primitive->value_as_Pooling()->poolingMode(); }
bool Pooling::GetGlobal() const { return this->primitive->value_as_Pooling()->global(); }
int Pooling::GetWindowW() const { return this->primitive->value_as_Pooling()->windowW(); }
int Pooling::GetWindowH() const { return this->primitive->value_as_Pooling()->windowH(); }
int Pooling::GetStrideW() const { return this->primitive->value_as_Pooling()->strideW(); }
int Pooling::GetStrideH() const { return this->primitive->value_as_Pooling()->strideH(); }
int Pooling::GetPadRight() const { return this->primitive->value_as_Pooling()->padRight(); }
int Pooling::GetPadLeft() const { return this->primitive->value_as_Pooling()->padLeft(); }
int Pooling::GetPadDown() const { return this->primitive->value_as_Pooling()->padDown(); }
int Pooling::GetPadUp() const { return this->primitive->value_as_Pooling()->padUp(); }
int Pooling::GetPadMode() const { return this->primitive->value_as_Pooling()->padMode(); }
int Pooling::GetRoundMode() const { return this->primitive->value_as_Pooling()->roundMode(); }


void SetFormat(int format){}
void SetPoolingMode(int pooling_mode){}
void SetGlobal(bool global){}
void SetWindowW(int window_w){}
void SetWindowH(int window_h){}
void SetStrideW(int stride_w){}
void SetStrideH(int stride_j){}
void SetPadRight(int pad_right){}
void SetPadLeft(int pad_left){}
void SetPadDown(int pad_down){}
void SetPadUp(int pad_up){}
void SetPadMode(int pad_mode){}
void SetRoundMode(int round_mode){}
}  // namespace mindspore
