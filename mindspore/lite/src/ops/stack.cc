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

#include "src/ops/stack.h"

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int Stack::GetAxis() const { return 0; }
int Stack::GetN() const { return 0; }
std::vector<int> Stack::GetIsScale() const { return std::vector<int>(); }

void Stack::SetAxis(int axis) {}
void Stack::SetN(int n) {}
void Stack::SetIsScale(const std::vector<int> &is_scale) {}

#else

int Stack::GetAxis() const { return 0; }
int Stack::GetN() const { return 0; }
std::vector<int> Stack::GetIsScale() const { return std::vector<int>(); }
int Stack::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  return RET_OK;
}
#endif
int Stack::InferShape(std::vector<Tensor *> inputs, std::vector<Tensor *> outputs) { return RET_OK; }
}  // namespace lite
}  // namespace mindspore
