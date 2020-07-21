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

#include "eltwise.h"
#include "csrc/operator/cpu/fp32/eltwise_fp32.h"

namespace mindspore {
namespace predict_c {
OpEltwise::OpEltwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpEltwise");
  auto eltwiseParam = opDef.attr_as_Eltwise();
  eltwiseMode = eltwiseParam->mode();
}

int OpEltwise::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  for (size_t i = 0; i < inputs.size(); i++) {
    Tensor* inTensor = inputs[i];
    if (inTensor->GetFormat() != Format_NHWC) {
      inTensor->SetFormat(Format_NC4HW4);
    }
  }
  outputs[0]->SetDims(inputs[0]->GetDims());
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  outputs[0]->SetDataType(inputs[0]->GetDataType());
  return RET_OK;
}

EltwiseFp32 *CreateFp32Eltwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<EltwiseFp32> op(new EltwiseFp32(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 eltwise InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 eltwise init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *EltwiseCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 eltwise op.");
    auto op = CreateFp32Eltwise(inputs, outputs, opDef, ctx, desc);
    return op;
  }
  return nullptr;
}

REG_OP(kCPU, OpT_Eltwise, EltwiseCreate)
}  // namespace predict_c
}  // namespace mindspore
