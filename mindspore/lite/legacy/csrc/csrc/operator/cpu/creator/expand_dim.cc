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

#include "expand_dim.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
OpExpandDim::OpExpandDim(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpFullConnection");
  auto expandDimParam = opDef.attr_as_ExpandDims();
  MS_ASSERT(expandDimParam != nullptr);
  dim = expandDimParam->dim();
  name = opDef.name()->data();
}

int OpExpandDim::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kExpandDimsInputNum) {
    MS_LOGE("The number of input for expandDim must be %u, nodeName: %s", kExpandDimsInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kExpandDimsOutputNum) {
    MS_LOGE("The number of output for expandDim must be %u, nodeName: %s", kExpandDimsOutputNum, name.c_str());
    return RET_ERROR;
  }

  auto inShape = inputs.front()->GetDims();
  if (dim < 0) {
    dim += inShape.size();
  }
  if (dim > inputs.front()->GetDims().size()) {
    MS_LOGE("attribute dim out of range, node : %s", name.c_str());
    return RET_ERROR;
  }
  auto outShape = inputs.front()->GetDims();
  outShape.insert(dim, 1);

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(inputs.front()->GetFormat());
  outputs.front()->SetDataType(inputs.front()->GetDataType());

  return RET_OK;
}

int OpExpandDim::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kExpandDimsInputNum);
  MS_ASSERT(outputs.size() == kExpandDimsOutputNum);

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  (void)memcpy(outTensor->GetData(), inTensor->GetData(), inTensor->GetDataSize());
  return RET_OK;
}

OpBase *ExpandDimsCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpExpandDim(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpExpandDim return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpExpandDim InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpExpandDim inputs Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_ExpandDims, ExpandDimsCreate)
}  // namespace predict_c
}  // namespace mindspore
