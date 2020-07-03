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

#include "resize.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
#define kResizeInputNum 1
#define kResizeInputTensorIndex0 0
#define kResizeOutputTensorIndex 0

OpResize::OpResize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpResize");
  auto resizeParam = opDef.attr_as_Resize();
  MS_ASSERT(resizeParam != nullptr);
  newHeight = resizeParam->newHeight();
  newWidth = resizeParam->newWidth();
}

int OpResize::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kResizeInputNum) {
    MS_LOGE("The number of input for reshape must be %u", kResizeInputNum);
    return RET_ERROR;
  }
  if (inputs[kResizeInputTensorIndex0]->GetDims().size() != 4) {
    MS_LOGE("The input must have %d dims", 4);
    return RET_ERROR;
  }

  auto &inTensor = inputs[kResizeInputTensorIndex0];
  if (inputs[kResizeInputTensorIndex0]->GetFormat() == Format_NCHW) {
    outputs[kResizeOutputTensorIndex]->SetFormat(Format_NCHW);
    int64_t vec[] = {inTensor->Batch(), inTensor->Channel(), newHeight, newWidth};
    outputs[kResizeOutputTensorIndex]->SetDims(Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  } else if (inputs[kResizeInputTensorIndex0]->GetFormat() == Format_NC4HW4) {
    outputs[kResizeOutputTensorIndex]->SetFormat(Format_NC4HW4);
    int64_t vec[] = {inTensor->Batch(), inTensor->Channel(), newHeight, newWidth};
    outputs[kResizeOutputTensorIndex]->SetDims(Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  } else {
    outputs[kResizeOutputTensorIndex]->SetFormat(Format_NHWC);
    int64_t vec[] = {inTensor->Batch(), newHeight, newWidth, inTensor->Channel()};
    outputs[kResizeOutputTensorIndex]->SetDims(Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  }

  for (size_t i = 0; i < outputs.size(); i++) {
      outputs[i]->SetDataType(DataType_DT_FLOAT);
  }

  return RET_OK;
}

OpBase *ResizeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpResize(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpResize return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpResize InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpResize Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPUInferShape, OpT_Resize, ResizeCreate)
}  // namespace predict_c
}  // namespace mindspore
