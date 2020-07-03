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

#include "transpose.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
OpTranspose::OpTranspose(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpTranspose");
  auto transposeParam = opDef.attr_as_Transpose();
  MS_ASSERT(transposeParam != nullptr);
  conjugate = transposeParam->conjugate();
  if (transposeParam->perm() != nullptr) {
    this->perm.resize(transposeParam->perm()->size());
    for(size_t i = 0; i < perm.size(); i++){
      perm[i] = (*(transposeParam->perm()))[i];
    }
  }
  MS_ASSERT(opDef.name() != nullptr);
  name = opDef.name()->c_str();
}

int OpTranspose::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kTransposeInputNum) {
    MS_LOGE("OpTranspose should has %d inputs, actual : %zu", kTransposeInputNum, inputs.size());
    return RET_ERROR;
  }
  if (outputs.size() != kTransposeOutputNum) {
    MS_LOGE("OpTranspose should has %d outputs, actual : %zu", kTransposeOutputNum, outputs.size());
    return RET_ERROR;
  }

  if (perm.size() < 2) {
    MS_LOGE("Only support perm bigger than one dim");
    return RET_ERROR;
  }

  if (conjugate) {
    MS_LOGE("Not support conjugate now");
    return RET_ERROR;
  }

  auto &inTensor = inputs.front();
  auto &outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  auto inShape = inTensor->GetDims();
  Vector<int64_t> outShape(inShape.size());
  for (int i = 0; i < inShape.size(); i++) {
    outShape[i] = inShape.at(perm[i]);
  }
  outTensor->SetDims(outShape);
  outTensor->SetDataType(inTensor->GetDataType());
  outTensor->SetFormat(inTensor->GetFormat());
  return RET_OK;
}

int OpTranspose::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kTransposeInputNum);
  MS_ASSERT(outputs.size() == kTransposeOutputNum);
  auto &inTensor = inputs.front();
  auto &outTensor = outputs.front();
  MS_ASSERT(inTensor != nullptr);
  MS_ASSERT(outTensor != nullptr);
  auto dataType = inTensor->GetDataType();
  switch (dataType) {
    case DataType_DT_UINT8:
      DoTranspose<uint8_t>(*inTensor, outTensor);
      break;
    case DataType_DT_FLOAT:
      DoTranspose<float>(*inTensor, outTensor);
      break;
    default:
      MS_LOGE("unsupported dataType: %d", dataType)
      return RET_ERROR;
  }
  return RET_OK;
}

OpBase *TransposeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpTranspose(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpTranspose return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTranspose InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpTranspose Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Transpose, TransposeCreate)
}  // namespace predict_c
}  // namespace mindspore
