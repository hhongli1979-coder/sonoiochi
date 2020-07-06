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

#include "biasadd.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"

#include "add.h"

namespace mindspore {
namespace predict_c {
#define kBiasAddInputNum 2
#define kBiasAddInputTensorIndex 0
#define kBiasAddOutputTensorIndex 0

OpBiasAdd::OpBiasAdd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpBiasAdd");
  DataType dataType = inputs.at(0)->GetDataType();
  switch (dataType) {
    case DataType_DT_FLOAT: {
      biasAdd = new (std::nothrow) OpAdd<float>(inputs, outputs, opDef, ctx, desc);
      break;
    }
    case DataType_DT_UINT8: {
      biasAdd = new (std::nothrow) OpAdd<uint8_t>(inputs, outputs, opDef, ctx, desc);
      break;
    }
    default:
      MS_LOGE("Not support data type %d now", dataType);
      break;
  }
}

int OpBiasAdd::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kBiasAddInputNum) {
    MS_LOGE("OpBiasAdd should has %d inputs, actual : %zu", kBiasAddInputNum, inputs.size());
    return RET_ERROR;
  }

  outputs[kBiasAddOutputTensorIndex]->SetDims(inputs[kBiasAddInputTensorIndex]->GetDims());
  return RET_OK;
}

int OpBiasAdd::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  Format inputFormat = inputs.at(0)->GetFormat();
  MS_ASSERT(inputFormat == Format_NCHW || inputFormat == Format_NHWC);
  MS_ASSERT(inputs.size() == 2);
  MS_ASSERT(inputs.at(1)->GetNDim() == 1);
  int64_t inChannel;
  if (inputs.at(0)->GetNDim() == 4) {
    inChannel = inputs.at(0)->Channel();
  } else {
    inChannel = inputs.at(0)->GetDims()[1];
  }
  MS_ASSERT(inChannel == inputs.at(1)->GetElementSize());
  biasAdd->InferShape(inputs, outputs);
  Vector<mindspore::predict_c::Tensor *> newInputs(inputs);
  int ret;
  if (inputFormat == Format_NCHW) {
    int64_t newDims[] = {1, inChannel, 1, 1};
    newInputs.at(1)->SetDims(Vector<int64_t >(newDims, sizeof(newDims)/sizeof(newDims[0])));
    ret = biasAdd->Execute(newInputs, outputs);
  } else {
    ret = biasAdd->Execute(inputs, outputs);
  }
  if (ret != RET_OK) {
    MS_LOGE("BiasAdd execute failed.");
  }
  return RET_OK;
}

OpBase *BiasAddCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpBiasAdd(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpBiasAdd return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpBiasAdd InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpBiasAdd Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_BiasAdd, BiasAddCreate)
}  // namespace predict_c
}  // namespace mindspore