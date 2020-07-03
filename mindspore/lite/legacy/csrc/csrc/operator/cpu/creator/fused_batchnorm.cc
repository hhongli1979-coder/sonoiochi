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

#include "fused_batchnorm.h"
#include "csrc/op_registry.h"
#include <math.h>

namespace mindspore {
namespace predict_c {
OpFusedBatchNorm::OpFusedBatchNorm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpFusedBatchNorm");
  auto batchNormParam = opDef.attr_as_FusedBatchNorm();
  epsilon = batchNormParam->epsilon();
}

int OpFusedBatchNorm::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kFusedBatchNormInputNum) {
    MS_LOGE("OpFusedBatchNorm should has %d inputs, actual : %zu", kFusedBatchNormInputNum, inputs.size());
    return RET_ERROR;
  }

  auto input = inputs[0];
  for (int i = 1; i < kFusedBatchNormInputNum; i++) {
    if (inputs[i]->GetDims().at(0) != input->GetDims().at(1)) {
      MS_LOGE("Parameters of op FusedBatchNorm should shave same shape of input channel.");
      return RET_ERROR;
    }
  }

  auto dims = inputs[0]->GetDims();
  batch = dims[0];
  if (batch != 1) {
    MS_LOGE("Only support FusedBatchNorm op for single batch.");
    return RET_ERROR;
  }
  channel = dims[1];

  if (dims.size() == 2) {
    unit = 1;
  } else {
    unit = dims[2] * dims[3];
  }
  return RET_OK;
}

template <typename T>
int OpFusedBatchNorm::FusedBatchNormRun(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inputPtr = (T *)inputs[0]->GetData();
  auto scalePtr = (T *)inputs[1]->GetData();
  auto offsetPtr = (T *)inputs[2]->GetData();
  auto meanPtr = (T *)inputs[3]->GetData();
  auto variancePtr = (T *)inputs[4]->GetData();
  auto outputPtr = (T *)outputs[0]->GetData();

  for (size_t i = 0; i < channel; i++) {
    auto varianceSqrt = sqrt(variancePtr[i] + epsilon);
    for (size_t j = 0; j < unit; j++) {
      outputPtr[i * unit + j] = (inputPtr[i * unit + j] - meanPtr[i]) / varianceSqrt * scalePtr[i] + offsetPtr[i];
    }
  }
  return RET_OK;
}

int OpFusedBatchNorm::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto curFormat = inputs[0]->GetFormat();
  auto ret = PreExecute(inputs, outputs, Format_NCHW);
  if (ret != RET_OK) {
    MS_LOGE("OpFusedBatchNorm PreExecute failed.");
  }

  switch (inputs[0]->GetDataType()) {
    case DataType_DT_UINT8: {
      FusedBatchNormRun<uint8_t>(inputs, outputs);
    } break;
    case DataType_DT_FLOAT: {
      FusedBatchNormRun<float>(inputs, outputs);
    } break;
    default: {
      MS_LOGE("Unsupported dataType for inner op FusedBatchNorm: %d", inputs[0]->GetDataType());
      return RET_ERROR;
    }
  }

  ret = PostExecute(inputs, outputs, curFormat);
  if (ret != RET_OK) {
    MS_LOGE("OpFusedBatchNorm PostExecute failed.");
  }
  return RET_OK;
}

OpBase *FusedBatchNormCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpFusedBatchNorm(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpFusedBatchNorm return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpFusedBatchNorm InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpFusedBatchNorm Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_FusedBatchNorm, FusedBatchNormCreate)
}  // namespace predict_c
}  // namespace mindspore
