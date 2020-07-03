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

#include "cast.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpCast::OpCast(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpCast");
  auto castParam = opDef.attr_as_Cast();
  MS_ASSERT(castParam != nullptr);
  name = opDef.name()->data();
  srcDType = DataType(castParam->srcT());
  dstDType = DataType(castParam->dstT());
}

int OpCast::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == castInputNum);
  MS_ASSERT(outputs.size() == castOutputNum);
  MS_ASSERT(srcDType == DataType_DT_INT32);

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();
  MS_ASSERT(srcDType == inTensor->GetDataType());
  auto srcData = static_cast<int32_t *>(inTensor->GetData());
  MS_ASSERT(srcData != nullptr);
  switch (dstDType) {
    case DataType_DT_FLOAT16: {
      MS_LOGE("Float16 is not supported now");
      return RET_ERROR;
    }
    case DataType_DT_FLOAT: {
      auto dstData = static_cast<float *>(outTensor->GetData());
      auto dstShapeSize = outTensor->GetElementSize();
      for (size_t i = 0; i < dstShapeSize; i++) {
        dstData[i] = float(srcData[i]);
      }
    } break;
    default: {
      MS_LOGE("SrcT only support DT_FLOAT16 or DT_FLOAT, node : %s", name.c_str());
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int OpCast::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != castInputNum) {
    MS_LOGE("Op Cast should has %d input, int face %zu", castInputNum, inputs.size());
    return RET_ERROR;
  }
  if (outputs.size() != castOutputNum) {
    MS_LOGE("Op Cast should has %d output, int face %zu", castInputNum, inputs.size());
    return RET_ERROR;
  }

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();

  if (srcDType != DataType_DT_INT32) {
    MS_LOGE("SrcT only support DT_INT32, node : %s", name.c_str());
    return RET_ERROR;
  }
  if (srcDType != inTensor->GetDataType()) {
    MS_LOGE("SrcType(%d) are not equal to input tensor dataType(%d), node : %s", srcDType, inTensor->GetDataType(),
            name.c_str());
    return RET_ERROR;
  }
  if (dstDType != DataType_DT_FLOAT16 && dstDType != DataType_DT_FLOAT) {
    MS_LOGE("SrcT only support DT_FLOAT16 or DT_FLOAT, node : %s", name.c_str());
    return RET_ERROR;
  }

  outTensor->SetDims(inTensor->GetDims());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDataType(dstDType);
  return RET_OK;
}

OpBase *CastCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpCast(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpCast return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpCast InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpCast Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Cast, CastCreate)
}  // namespace predict_c
}  // namespace mindspore
