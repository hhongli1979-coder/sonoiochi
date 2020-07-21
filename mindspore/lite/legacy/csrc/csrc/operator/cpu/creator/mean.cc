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

#include "mean.h"
#include "csrc/op_registry.h"
#include "common_c/utils.h"

namespace mindspore {
namespace predict_c {
OpMean::OpMean(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc) {
//  MS_LOGD("buildin ops: OpMean");
//  auto meanParam = opDef.attr_as_Mean();
//  MS_ASSERT(meanParam != nullptr);
//  keepDims = meanParam->keepDims();
//  auto axisVector = meanParam->axis();
//  for (auto iter = axisVector->begin(); iter != axisVector->end(); iter++) {
//    axises.emplace_back(*iter);
//  }
}

int OpMean::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
//  if (inputs.size() != KMeanInputNum) {
//    MS_LOGE("OpMean should has %d inputs, actual : %zu", KMeanInputNum, inputs.size());
//    return RET_ERROR;
//  }
//  auto &inTensor = inputs.at(0);
//  MS_ASSERT(inTensor != nullptr);
//  auto &outTensor = outputs.at(0);
//  MS_ASSERT(outTensor != nullptr);
//
//  auto inShape = inTensor->GetDims();
//  Vector<int64_t> outShape;
//  for (size_t i = 0; i < inShape.size(); i++) {
//    if (IsContain(axises, (int32_t)i)) {
//      if (keepDims) {
//        outShape.push_back(1);
//      }
//    } else {
//      outShape.push_back(inShape[i]);
//    }
//  }
//  outTensor->SetFormat(inTensor->GetFormat());
//  outTensor->SetDims(std::move(outShape));
  return RET_OK;
}

OpBase *MeanCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpMean(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpMean return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpMean InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpMean Init Failed");
    return nullptr;
  }
  return op;
}

//REG_OP(kCPUInferShape, OpT_Mean, MeanCreate)
}  // namespace predict_c
}  // namespace mindspore