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

#include "scale.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpScale::OpScale(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpScale");
  MS_ASSERT(opDef.fmkType() == FmkType_CAFFE);
}

int OpScale::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kScaleInputNum) {
    MS_LOGE("OpScale should has %d inputs, actual : %zu", kScaleInputNum, inputs.size());
    return RET_ERROR;
  }

  auto input = inputs[0];
  auto scale = inputs[1];
  auto offset = inputs[2];
  if (scale->GetDims().at(0) != input->GetDims().at(1)) {
    MS_LOGE("Scale of op scale should shave same shape of input channel.");
    return RET_ERROR;
  }
  if (offset->GetDims().at(0) != input->GetDims().at(1)) {
    MS_LOGE("Offset of op scale should shave same shape of input channel.");
    return RET_ERROR;
  }

  auto dims = inputs[0]->GetDims();
  batch = dims[0];
  if (batch != 1) {
    MS_LOGE("Only support scale op for single batch.");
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
int OpScale::ScaleRun(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inputPtr = (T *)inputs[0]->GetData();
  auto scalePtr = (T *)inputs[1]->GetData();
  auto offsetPtr = (T *)inputs[2]->GetData();
  auto outputPtr = (T *)outputs[0]->GetData();

  for (size_t i = 0; i < channel; i++) {
    for (size_t j = 0; j < unit; j++) {
      outputPtr[i * unit + j] = inputPtr[i * unit + j] * scalePtr[i] + offsetPtr[i];
    }
  }
  return RET_OK;
}

int OpScale::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto curFormat = inputs[0]->GetFormat();
  auto ret = PreExecute(inputs, outputs, Format_NCHW);
  if (ret != RET_OK) {
    MS_LOGE("OpScale PreExecute failed.");
  }

  switch (inputs[0]->GetDataType()) {
    case DataType_DT_UINT8: {
      ScaleRun<uint8_t>(inputs, outputs);
    } break;
    case DataType_DT_FLOAT: {
      ScaleRun<float>(inputs, outputs);
    } break;
    default: {
      MS_LOGE("Unsupported dataType for inner op scale: %d", inputs[0]->GetDataType());
      return RET_ERROR;
    }
  }

  ret = PostExecute(inputs, outputs, curFormat);
  if (ret != RET_OK) {
    MS_LOGE("OpScale PostExecute failed.");
  }
  return RET_OK;
}

OpBase *ScaleCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpScale(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpScale return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpScale InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpScale Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Scale, ScaleCreate)
}  // namespace predict_c
}  // namespace mindspore
