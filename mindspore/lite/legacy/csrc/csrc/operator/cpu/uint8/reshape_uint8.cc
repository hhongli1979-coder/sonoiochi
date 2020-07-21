/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "reshape_uint8.h"

namespace mindspore {
namespace predict_c {
ReshapeUint8::ReshapeUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                           const Vector<mindspore::predict_c::Tensor *> &outputs,
                           const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                           const mindspore::predict_c::OpDesc &desc)
    : OpReshape(inputs, outputs, opDef, ctx, desc) {}

int ReshapeUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int ReshapeUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(2 == inputs.size() || 1 == inputs.size());
  MS_ASSERT(1 == outputs.size());

  auto &input = inputs[0];
  auto &output = outputs[0];
  (void)memcpy(output->GetData(), input->GetData(), inputs[0]->GetDataSize());
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
