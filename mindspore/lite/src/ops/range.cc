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

#include <algorithm>
#include "src/ops/range.h"

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int Range::GetDType() const { return 0; }
int Range::GetStart() const { return 0; }
int Range::GetLimit() const { return 0; }
int Range::GetDelta() const { return 0; }

void Range::SetDType(int d_type) {}
void Range::SetStart(int start) {}
void Range::SetLimit(int limit) {}
void Range::SetDelta(int delta) {}
int Range::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) { return RET_OK; }
#else

int Range::GetDType() const { return 0; }
int Range::GetStart() const { return 0; }
int Range::GetLimit() const { return 0; }
int Range::GetDelta() const { return 0; }
int Range::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  return RET_OK;
}

#endif

int Range::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) { return RET_OK; }
}  // namespace lite
}  // namespace mindspore
