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

#include "split.h"
#include "csrc/operator/cpu/fp32/split_fp32.h"

namespace mindspore {
namespace predict_c {
OpSplit::OpSplit(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpSplit");
  auto param = opDef.attr_as_Split();
  MS_ASSERT(param != nullptr);
  numberSplit = param->numberSplit();
  splitDim = param->splitDim();
  auto sizeSplitsFlat = param->sizeSplits();
  if (sizeSplitsFlat != nullptr) {
    for (auto iter = sizeSplitsFlat->begin(); iter != sizeSplitsFlat->end(); iter++) {
      sizeSplits.emplace_back(*iter);
    }
  }
}

int OpSplit::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto xShape = inputs[0]->GetDims();

  for (int i = 0; i < numberSplit; i++) {
    Vector<int64_t> outputShape(xShape);
    auto splitDimI = sizeSplits.empty() ? xShape[splitDim] / numberSplit : sizeSplits[i];
    outputShape[splitDim] = splitDimI;
    outputs[i]->SetDims(outputShape);
    outputs[i]->SetFormat(inputs[0]->GetFormat());
  }
  return RET_OK;
}

SplitFp32 *CreateFp32Split(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<SplitFp32> op(new SplitFp32(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 split InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 split init failed");
  }
  return op.release();
}

OpBase *SplitCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 split op.");
    auto op = CreateFp32Split(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_Split, SplitCreate)

}  // namespace predict_c
}  // namespace mindspore
