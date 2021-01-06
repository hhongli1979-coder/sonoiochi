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

#include "src/ops/pooling.h"
#include <memory>
#include <string>
#include <vector>

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {

#ifdef PRIMITIVE_WRITEABLE
int Pooling::GetFormat() const { return 0; }
int Pooling::GetPoolingMode() const { return 0; }
bool Pooling::GetGlobal() const { return false; }
int Pooling::GetWindowW() const { return 0; }
int Pooling::GetWindowH() const { return 0; }
int Pooling::GetStrideW() const { return 0; }
int Pooling::GetStrideH() const { return 0; }
int Pooling::GetPadMode() const { return 0; }
int Pooling::GetPadUp() const { return 0; }
int Pooling::GetPadDown() const { return 0; }
int Pooling::GetPadLeft() const { return 0; }
int Pooling::GetPadRight() const { return 0; }
int Pooling::GetRoundMode() const { return 0; }
int Pooling::GetActivationType() const { return 0; }
int Pooling::GetAvgMode() const { return 0; }

void Pooling::SetFormat(int format) {}
void Pooling::SetPoolingMode(int pooling_mode) {}
void Pooling::SetGlobal(bool global) {}
void Pooling::SetWindowW(int window_w) {}
void Pooling::SetWindowH(int window_h) {}
void Pooling::SetStrideW(int stride_w) {}
void Pooling::SetStrideH(int stride_h) {}
void Pooling::SetPadMode(int pad_mode) {}
void Pooling::SetPadUp(int pad_up) {}
void Pooling::SetPadDown(int pad_down) {}
void Pooling::SetPadLeft(int pad_left) {}
void Pooling::SetPadRight(int pad_right) {}
void Pooling::SetRoundMode(int round_mode) {}
void Pooling::SetActivationType(int activation_type) {}
void Pooling::SetAvgMode(int avg_mode) {}

int Pooling::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) { return RET_OK; }

#else

int Pooling::GetFormat() const { return 0; }
int Pooling::GetPoolingMode() const { return 0; }
bool Pooling::GetGlobal() const { return false; }
int Pooling::GetWindowW() const { return 0; }
int Pooling::GetWindowH() const { return 0; }
int Pooling::GetStrideW() const { return 0; }
int Pooling::GetStrideH() const { return 0; }
int Pooling::GetPadMode() const { return 0; }
int Pooling::GetPadUp() const { return 0; }
int Pooling::GetPadDown() const { return 0; }
int Pooling::GetPadLeft() const { return 0; }
int Pooling::GetPadRight() const { return 0; }
int Pooling::GetRoundMode() const { return 0; }
int Pooling::GetActivationType() const { return 0; }
int Pooling::GetAvgMode() const { return 0; }

int Pooling::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  return RET_OK;
}
#endif

int Pooling::PadUp() const { return 0; }
int Pooling::PadDown() const { return 0; }
int Pooling::PadLeft() const { return 0; }
int Pooling::PadRight() const { return 0; }

int Pooling::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) { return RET_OK; }
}  // namespace lite
}  // namespace mindspore
