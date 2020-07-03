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

#include "softmax.h"
#include "csrc/operator/cpu/uint8/softmax_uint8.h"
#include "csrc/operator/cpu/fp32/softmax_fp32.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"


namespace mindspore {
namespace predict_c {
#define kSoftmaxInputNum 1
#define kSoftmaxInputTensorIndex 0
#define kSoftmaxOutputTensorIndex 0

OpSoftmax::OpSoftmax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpActivation");
  auto SoftmaxParam = opDef.attr_as_SoftMax();
  axis_ = SoftmaxParam->axis();
  fmk = opDef.fmkType();
}

int OpSoftmax::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kSoftmaxInputNum) {
    MS_LOGE("OpSoftmax should has %d inputs, actual : %zu", kSoftmaxInputNum, inputs.size());
    return RET_ERROR;
  }
  if (fmk == FmkType_CAFFE) {
    inputs[kSoftmaxInputTensorIndex]->SetFormat(Format_NCHW);
  }
  outputs[kSoftmaxOutputTensorIndex]->SetDims(inputs[kSoftmaxInputTensorIndex]->GetDims());
  outputs.at(kSoftmaxOutputTensorIndex)->SetDataType(inputs.at(kSoftmaxInputTensorIndex)->GetDataType());
  outputs.at(kSoftmaxOutputTensorIndex)->SetFormat(inputs.at(kSoftmaxInputTensorIndex)->GetFormat());
  return RET_OK;
}

OpBase *CreateFp32Softmax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<SoftmaxFp32> op(new SoftmaxFp32(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new SoftmaxFp32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SoftmaxFp32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SoftmaxFp32 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *CreateQuantSoftMax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<SoftmaxUint8> op(new SoftmaxUint8(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new SoftmaxUint8 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SoftmaxUint8 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("SoftmaxUint8 Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *SoftmaxCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create quant-softmax op.");
    auto op = CreateQuantSoftMax(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  MS_LOGD("create fp32-softmax op.");
  auto op = CreateFp32Softmax(inputs, outputs, opDef, ctx, desc);
  return op;
}

REG_OP(kCPU, OpT_SoftMax, SoftmaxCreate)
}  // namespace predict_c
}  // namespace mindspore
