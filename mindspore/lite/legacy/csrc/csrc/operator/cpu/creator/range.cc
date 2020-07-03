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

#include "range.h"
#include <math.h>

namespace mindspore {
namespace predict_c {
#define kRangeInputNum 0
#define kRangeOutputNum 1

OpRange::OpRange(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpRangeFloat32");
  auto param = opDef.attr_as_Range();
  MS_ASSERT(param != nullptr);
  if (param->start()) start = param->start();
  if (param->delta()) delta = param->delta();
  limit = param->limit();
  dType = param->dType();
  fmk = opDef.fmkType();
  name = opDef.name()->data();
}

int OpRange::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                  const Vector<mindspore::predict_c::Tensor *> &outputs) {
  return RET_OK;
}

int OpRange::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                     const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == kRangeInputNum);
  MS_ASSERT(outputs.size() == kRangeOutputNum);
  auto outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);
  switch (dType) {
    case DataType_DT_INT32:
      DoRange<int32_t>(outTensor);
      break;
    case DataType_DT_FLOAT:
      DoRange<float>(outTensor);
      break;
    case DataType_DT_INT8:
      DoRange<int8_t>(outTensor);
      break;
    case DataType_DT_UINT8:
      DoRange<uint8_t>(outTensor);
      break;
    default: {
      MS_LOGE("Unsupported dataType: %d", dType);
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int OpRange::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                        const Vector<mindspore::predict_c::Tensor *> &outputs) {
  if (inputs.size() != kRangeInputNum) {
    MS_LOGE("The number of input for range must be %u, node : %s", kRangeInputNum, name.c_str());
    return RET_ERROR;
  }
  if (outputs.size() != kRangeOutputNum) {
    MS_LOGE("The number of output for range must be %u, node : %s", kRangeOutputNum, name.c_str());
    return RET_ERROR;
  }
  auto outTensor = outputs.front();
  MS_ASSERT(outTensor != nullptr);
  auto shapeSize = int64_t(ceil(float(limit - start) / delta));
  Vector<int64_t> outputShape(1);
  outputShape.push_back(shapeSize);
  outTensor->SetDims(outputShape);
  outTensor->SetDataType(dType);
  outTensor->SetFormat(fmk == FmkType_TF ? Format_NHWC : Format_NCHW);
  return RET_OK;
}

OpBase *RangeCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) OpRange(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpRange return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRange InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpRange Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Range, RangeCreate)

}  // namespace predict_c
}  // namespace mindspore