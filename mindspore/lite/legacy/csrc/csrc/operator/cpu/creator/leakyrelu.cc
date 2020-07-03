/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "leakyrelu.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
#define kLeakyReLUInputNum 1
#define kLeakyReLUInputTensorIndex 0
#define kLeakyReLUOutputTensorIndex 0

OpLeakyReLU::OpLeakyReLU(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpLeakyReLU");
}

int OpLeakyReLU::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kLeakyReLUInputNum) {
    MS_LOGE("OpLeakyReLU should has %d inputs, actual : %zu", kLeakyReLUInputNum, inputs.size());
    return RET_ERROR;
  }

  Tensor *input = inputs[kLeakyReLUInputTensorIndex];
  outputs[kLeakyReLUOutputTensorIndex]->SetFormat(input->GetFormat());
  if (outputs.size() >= 1 && inputs.size() >= 1) {
    outputs[kLeakyReLUOutputTensorIndex]->SetDims(input->GetDims());
  }
  return RET_OK;
}

OpBase *LeakyReLUCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpLeakyReLU(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpLeakyReLU return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLeakyReLU InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLeakyReLU Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPUInferShape, OpT_LeakyReLU, LeakyReLUCreate)
}  // namespace predict_c
}  // namespace mindspore