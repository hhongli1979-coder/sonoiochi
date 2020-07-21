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

#include "quant_dtype_cast.h"
#include "csrc/op_registry.h"
#include "csrc/op_common.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
OpQuantDTypeCast::OpQuantDTypeCast(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpQuantDTypeCast");
  auto param = opDef.attr_as_QuantDTypeCast();
  name = opDef.name()->data();
  srcDType = DataType(param->srcT());
  dstDType = DataType(param->dstT());
  threadCount = ctx->threadNum;
}

STATUS OpQuantDTypeCast::Float2UInt8Execute(int task_id) {
  int threadNumber = std::max(threadCount, 1);
  int countUnit = UP_DIV(srcShapeSize, threadNumber);

  size_t shapeSize = (task_id + 1) * countUnit < srcShapeSize ? countUnit : srcShapeSize - task_id * countUnit;
  auto srcData = static_cast<float *>(srcTensor->GetData()) + task_id * countUnit;
  auto datData = static_cast<uint8_t *>(dstTensor->GetData()) + task_id * countUnit;
  auto ret = Quantization(srcData, datData, shapeSize, quantParams);
  return ret;
}

int Float2UInt8QuantizationRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *op = (OpQuantDTypeCast *)cdata;
  return op->Float2UInt8Execute(task_id);
}

int OpQuantDTypeCast::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == quantDtypeCastInputNum);
  MS_ASSERT(outputs.size() == quantDtypeCastOutputNum);
  srcTensor = inputs.front();
  dstTensor = outputs.front();
  MS_ASSERT(srcTensor != nullptr);
  MS_ASSERT(dstTensor != nullptr);

  quantParams = srcTensor->GetQuantParams();
  srcShapeSize = srcTensor->GetElementSize();
  threadCount = MSMIN(threadCount, srcShapeSize);

  auto curFormat = srcTensor->GetFormat();
  auto status = PreExecute(inputs, outputs, curFormat);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed");
    return status;
  }
  if (srcDType == DataType_DT_UINT8 && dstDType == DataType_DT_FLOAT) {
    status = InverseQuantization(srcTensor, dstTensor);
    if (status != RET_OK) {
      MS_LOGE("InverseQuantization failed");
      return status;
    }
  } else if (srcDType == DataType_DT_FLOAT && dstDType == DataType_DT_UINT8) {
    status = LiteBackendParallelLaunch(Float2UInt8QuantizationRun, this, threadCount);
    if (status != RET_OK) {
      MS_LOGE("Quantization failed");
      return status;
    }
  } else {
    MS_LOGE("Unsupported srcDataType(%d) and dstDataType(%d)", srcDType, dstDType);
    return RET_ERROR;
  }
  return PostExecute(inputs, outputs, curFormat);
}

int OpQuantDTypeCast::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != quantDtypeCastInputNum) {
    MS_LOGE("Op QuantDTypeCast should has %d input, int face %zu", quantDtypeCastInputNum, inputs.size());
    return RET_ERROR;
  }
  if (outputs.size() != quantDtypeCastOutputNum) {
    MS_LOGE("Op QuantDTypeCast should has %d output, int face %zu", quantDtypeCastOutputNum, inputs.size());
    return RET_ERROR;
  }

  auto inTensor = inputs.front();
  auto outTensor = outputs.front();

  if (inTensor->GetDataType() != srcDType) {
    MS_LOGE("node %s inTensor dataType(%d) is not equal to cast srcDataType(%d)", name.c_str(), inTensor->GetDataType(),
            srcDType);
    return RET_ERROR;
  }

  outTensor->SetDims(inTensor->GetDims());
  outTensor->SetFormat(inTensor->GetFormat());
  outTensor->SetDataType(dstDType);
  return RET_OK;
}

OpBase *QuantDTypeCastCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) OpQuantDTypeCast(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpQuantDTypeCast return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpQuantDTypeCast InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpQuantDTypeCast Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_QuantDTypeCast, QuantDTypeCastCreate)
}  // namespace predict_c
}  // namespace mindspore
