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

#include "csrc/operator/cpu/creator/nhwc2nchw.h"
#include "common_c/common.h"
#include "csrc/op_common.h"
#include "csrc/runtime/runtime_api.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {
int NhwcToNchwRun(int tid, TVMParallelGroupEnv *penv, void *cdata) {
  auto *op = (Nhwc2NchwFloat32 *)cdata;
  switch (op->GetExecuteDataType()) {
    case DataType_DT_FLOAT: {
      op->ConvertNhwcToNchw<float>(tid);
    } break;
    case DataType_DT_UINT8: {
      op->ConvertNhwcToNchw<uint8_t>(tid);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", op->GetExecuteDataType());
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int NhwcToNc4hw4Run(int tid, TVMParallelGroupEnv *penv, void *cdata) {
  auto *op = (Nhwc2NchwFloat32 *)cdata;
  switch (op->GetExecuteDataType()) {
    case DataType_DT_FLOAT: {
      return op->ConvertNhwcToNc4hw4(DataType_DT_FLOAT, tid);
    }
    case DataType_DT_UINT8: {
      return op->ConvertNhwcToNc4hw4(DataType_DT_UINT8, tid);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", op->GetExecuteDataType());
      return RET_ERROR;
    }
  }
}

STATUS Nhwc2NchwFloat32::ConvertNhwcToNc4hw4(DataType dataType, int tid) {
  if (dataType == DataType_DT_FLOAT) {
    NHWCToNC4HW4(static_cast<const float *>(srcData), static_cast<float *>(dstData), area, n, c, tid, threadNum);
  } else if (dataType == DataType_DT_UINT8) {
    NHWCToNC4HW4Uint8(static_cast<const uint8_t *>(srcData), static_cast<uint8_t *>(dstData), area, n, c, tid,
                      threadNum);
  } else {
    MS_LOGE("Unsupport dataType: %d", dataType);
    return RET_ERROR;
  }
  return RET_OK;
}

int Nhwc2NchwFloat32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }

int Nhwc2NchwFloat32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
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

  if (inputs[0]->GetFormat() == Format_NHWC && outputs[0]->GetFormat() == Format_NC4HW4) {
    MS_LOGD("NhwcToNc4hw4 %p %p", inputs[0], outputs[0]);
    auto workNum = threadNum;
    if (workNum > area) {
      workNum = area;
    }
    auto ret = LiteBackendParallelLaunch(NhwcToNc4hw4Run, this, threadNum);
    if (ret != RET_OK) {
      MS_LOGE("NhwcToNc4hw4Run failed");
      return RET_ERROR;
    }
  } else {
    auto ret = LiteBackendParallelLaunch(NhwcToNchwRun, this, threadNum);
    if (ret != RET_OK) {
      MS_LOGE("NhwcToNchwRun failed");
      return RET_ERROR;
    }
  }

  return RET_OK;
}

int Nhwc2NchwFloat32::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inTensor = inputs.front();
  MS_ASSERT(inTensor->GetFormat() == Format_NHWC);
  n = inTensor->Batch();
  c = inTensor->Channel();
  h = inTensor->Height();
  w = inTensor->Width();
  area = h * w;
  MS_ASSERT(inTensor->GetNDim() == kNHWCDimNumber);
  Vector<int64_t> outShape(kNCHWDimNumber);
  outShape[NCHW_N] = n;
  outShape[NCHW_H] = h;
  outShape[NCHW_W] = w;
  outShape[NCHW_C] = c;

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(Format_NCHW);
  outputs.front()->SetDataType(inTensor->GetDataType());
  return RET_OK;
}

OpBase *Nhwc2NchwFloat32Create(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto op = new (std::nothrow) Nhwc2NchwFloat32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new Nhwc2NchwFloat32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Nhwc2NchwFloat32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Nhwc2NchwFloat32 Init Failed");
    return nullptr;
  }
  return op;
}

DataType Nhwc2NchwFloat32::GetExecuteDataType() { return this->dataType; }

REG_OP(kCPU, OpT_Nhwc2Nchw, Nhwc2NchwFloat32Create);
}  // namespace predict_c
}  // namespace mindspore
