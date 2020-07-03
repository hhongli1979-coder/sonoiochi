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

#include <src/operator/cpu/fp32/space_to_batch_nd_fp32.h>
#include "space_to_batch_nd.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpSpaceToBatch::OpSpaceToBatch(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpSpaceToBatch");
  auto param = opDef.attr_as_SpaceToBatch();
  MS_ASSERT(param != nullptr);

  for (size_t i = 0; i < param->blockShape()->size(); i++) {
    blockShape.push_back(param->blockShape()->Get(i));
  }
  for (size_t i = 0; i < param->paddings()->size(); i++) {
    paddings.push_back(param->paddings()->Get(i));
  }
}

int OpSpaceToBatch::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();
  Vector<int64_t> outputShape = xShape;
  for (size_t i = 0; i < blockShape.size(); i++) {
    outputShape[0] *= blockShape[i];
    outputShape[i + 1] = (xShape[i + 1] + paddings[i * 2] + paddings[i * 2 + 1]) / blockShape[i];
  }
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

OpBase *SpaceToBatchCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) SpaceToBatchNdFp32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpSpaceToBatch return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSpaceToBatch InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSpaceToBatch Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_SpaceToBatch, SpaceToBatchCreate)
}  // namespace predict_c
}  // namespace mindspore