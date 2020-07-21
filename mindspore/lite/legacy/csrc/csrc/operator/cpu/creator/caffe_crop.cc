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

#include "caffe_crop.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "csrc/operator/cpu/fp32/caffe_crop_fp32.h"

namespace mindspore {
namespace predict_c {
#define kCaffeCropInputNum 2

OpCaffeCrop::OpCaffeCrop(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpCaffeCrop");

  auto caffeCropParam = opDef.attr_as_CaffeCrop();
  MS_ASSERT(caffeCropParam != nullptr);

  axis = caffeCropParam->axis();
  auto offsetsVector = caffeCropParam->offsets();
  for (auto iter = offsetsVector->begin(); iter != offsetsVector->end(); iter++) {
    offsets.emplace_back(*iter);
  }
}

int OpCaffeCrop::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != kCaffeCropInputNum) {
    MS_LOGE("OpCaffeCrop should has %d inputs, actual : %zu", kCaffeCropInputNum, inputs.size());
    return RET_ERROR;
  }
  inputs[0]->SetFormat(Format_NC4HW4);
  inputs[1]->SetFormat(Format_NC4HW4);

  auto bigShape = inputs[0]->GetDims();
  auto smallShape = inputs[1]->GetDims();
  outputs[0]->SetDims(smallShape);
  outputs[0]->SetFormat(Format_NC4HW4);
  return RET_OK;
}

CaffeCropFp32 *CreateFp32CaffeCrop(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<CaffeCropFp32> op(new CaffeCropFp32(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 caffe crop InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 caffe crop init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *CaffeCropCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 CaffeCrop op.");
    auto op = CreateFp32CaffeCrop(inputs, outputs, opDef, ctx, desc);
    return op;
  }

  return nullptr;
}

REG_OP(kCPU, OpT_CaffeCrop, CaffeCropCreate)
}  // namespace predict_c
}  // namespace mindspore
