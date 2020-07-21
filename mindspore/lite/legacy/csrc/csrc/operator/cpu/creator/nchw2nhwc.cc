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

#include "csrc/operator/cpu/creator/nchw2nhwc.h"
#include "common_c/common.h"
#include "csrc/runtime/runtime_api.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {
int Nchw2NhwcRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *op = (Nchw2NhwcFloat32 *)cdata;
  switch (op->GetExecuteDataType()) {
    case DataType_DT_FLOAT: {
      op->ConvertNchwToNhwc<float>(task_id);
    } break;
    case DataType_DT_UINT8: {
      op->ConvertNchwToNhwc<uint8_t>(task_id);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", op->GetExecuteDataType());
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int Nc4hw4ToNhwcRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *op = (Nchw2NhwcFloat32 *)cdata;
  switch (op->GetExecuteDataType()) {
    case DataType_DT_FLOAT: {
      return op->ConvertNc4hw4ToNhwc(DataType_DT_FLOAT, task_id);
    }
    case DataType_DT_UINT8: {
      return op->ConvertNc4hw4ToNhwc(DataType_DT_UINT8, task_id);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", op->GetExecuteDataType());
      return RET_ERROR;
    }
  }
}

STATUS Nchw2NhwcFloat32::ConvertNc4hw4ToNhwc(DataType dataType, int tid) {
  MS_ASSERT(srcData != nullptr);
  MS_ASSERT(dstData != nullptr);
  if (dataType == DataType_DT_FLOAT) {
    NC4HW4ToNHWC(static_cast<const float *>(srcData), static_cast<float *>(dstData), area, n, c, tid, threadNum);
  } else if (dataType == DataType_DT_UINT8) {
    NC4HW4ToNHWCUint8(static_cast<const uint8_t *>(srcData), static_cast<uint8_t *>(dstData), area, n, c, tid,
                      threadNum);
  } else {
    MS_LOGE("Unsupport dataType: %d", dataType);
    return RET_ERROR;
  }
  return RET_OK;
}

int Nchw2NhwcFloat32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int Nchw2NhwcFloat32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  auto inTensor = inputs.front();
  auto outTensor = outputs.front();

  MS_ASSERT(inTensor->GetNDim() == outTensor->GetNDim());
  MS_ASSERT(outTensor->GetNDim() == kNCHWDimNumber);
  MS_ASSERT(n == outTensor->Batch());
  MS_ASSERT(c == outTensor->Channel());
  MS_ASSERT(h == outTensor->Height());
  MS_ASSERT(w == outTensor->Width());

  srcData = inTensor->GetData();
  dstData = outTensor->GetData();

  if (inputs[0]->GetFormat() == Format_NC4HW4 && outputs[0]->GetFormat() == Format_NHWC) {
    auto ret = LiteBackendParallelLaunch(Nc4hw4ToNhwcRun, this, threadNum);
    if (ret != RET_OK) {
      MS_LOGE("Nchw2NhwcRun failed");
      return RET_ERROR;
    }
  } else {
    auto workNum = threadNum;
    if (workNum > c) {
      workNum = c;
    }
    auto ret = LiteBackendParallelLaunch(Nchw2NhwcRun, this, threadNum);
    if (ret != RET_OK) {
      MS_LOGE("Nc4hw4ToNhwcRun failed");
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int Nchw2NhwcFloat32::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inTensor = inputs.front();
  MS_ASSERT(inTensor->GetFormat() == Format_NCHW || inTensor->GetFormat() == Format_NC4HW4);
  n = inTensor->Batch();
  c = inTensor->Channel();
  h = inTensor->Height();
  w = inTensor->Width();
  area = h * w;
  MS_ASSERT(inTensor->GetNDim() == kNCHWDimNumber);
  Vector<int64_t> outShape(kNHWCDimNumber);
  outShape[NHWC_N] = n;
  outShape[NHWC_H] = h;
  outShape[NHWC_W] = w;
  outShape[NHWC_C] = c;

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(Format_NHWC);
  outputs.front()->SetDataType(inTensor->GetDataType());
  return RET_OK;
}

DataType Nchw2NhwcFloat32::GetExecuteDataType() { return this->dataType; }

OpBase *Nchw2NhwcFloat32Creat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                              const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) Nchw2NhwcFloat32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new Nchw2NhwcFloat32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Nchw2NhwcFloat32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Nchw2NhwcFloat32 Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Nchw2Nhwc, Nchw2NhwcFloat32Creat);
}  // namespace predict_c
}  // namespace mindspore
