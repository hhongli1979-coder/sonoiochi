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

#include "src/ops/exp.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
float Exp::GetBase() const { return this->primitive_->value.AsExp()->base; }
void Exp::SetBase(float base) { this->primitive_->value.AsExp()->base = base; }

float Exp::GetShift() const { return this->primitive_->value.AsExp()->shift; }
void Exp::SetShift(float shift) { this->primitive_->value.AsExp()->shift = shift; }

float Exp::GetScale() const { return this->primitive_->value.AsExp()->scale; }
void Exp::SetScale(float scale) { this->primitive_->value.AsExp()->scale = scale; }

#else
int Exp::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  auto val_offset = schema::CreateExp(*fbb);
  auto prim_offset = schema::CreatePrimitive(*fbb, schema::PrimitiveType_Exp, val_offset.o);
  fbb->Finish(prim_offset);
  return RET_OK;
}

float Exp::GetBase() const { return this->primitive_->value_as_Exp()->base(); }
float Exp::GetShift() const { return this->primitive_->value_as_Exp()->shift(); }
float Exp::GetScale() const { return this->primitive_->value_as_Exp()->scale(); }
#endif

}  // namespace lite
}  // namespace mindspore
