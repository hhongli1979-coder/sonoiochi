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

#include "addn.h"
#include "csrc/op_registry.h"
#include "csrc/operator/cpu/fp32/addn_fp32.h"

namespace mindspore {
namespace predict_c {
OpAddN::OpAddN(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpAddN");
}

AddNFp32 *CreateFp32AddN(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<AddNFp32> op(new AddNFp32(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 addn InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 addn init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *AddNCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 addn op.");
    auto op = CreateFp32AddN(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_AddN, AddNCreate)
}  // namespace predict_c
}  // namespace mindspore