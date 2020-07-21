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

#include "rank.h"

namespace mindspore {
namespace predict_c {
#define kRankInputNum 1
#define kRankOutputNum 1

OpRank::OpRank(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpRankFloat32");
  auto param = opDef.attr_as_Rank();
  MS_ASSERT(param != nullptr);
  name = opDef.name()->data();
}

int OpRank::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                 const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpRank::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                    const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kRankInputNum);
  MS_ASSERT(outputs.size() == kRankOutputNum);
  auto outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);
  auto outPtr = static_cast<int32_t *>(outTensor->GetData());
  auto inputNDim = inputs.at(0)->GetNDim();
  if (inputNDim == 1 && inputs.at(0)->GetElementSize() == 1) {
      outPtr[0] = 0;
  } else {
      outPtr[0] = inputs.at(0)->GetNDim();
  }
  return RET_OK;
}

int OpRank::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (inputs.size() != kRankInputNum) {
    MS_LOGE("The number of input for rank must be %u, node : %s", kRankInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kRankOutputNum) {
    MS_LOGE("The number of output for rank must be %u, node : %s", kRankOutputNum, name.c_str());
    return RET_ERROR;
  }
  auto outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);
  Vector<int64_t> outputShape({1});
  outTensor->SetDims(outputShape);
  outTensor->SetDataType(DataType_DT_INT32);
  return RET_OK;
}

OpBase *RankCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpRank(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpRank return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRank InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRank Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Rank, RankCreate)

}  // namespace predict_c
}  // namespace mindspore