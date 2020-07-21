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

#include "fullyconnect.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "cinttypes"
#include "csrc/operator/cpu/fp32/fullyconnect_fp32.h"

namespace mindspore {
namespace predict_c {
OpFullConnection::OpFullConnection(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  MS_LOGD("buildin ops: OpFullConnection");
  auto fullConnectionParam = opDef.attr_as_FullConnection();
  MS_ASSERT(fullConnectionParam != nullptr);
  axis = fullConnectionParam->axis();
  hasBias = fullConnectionParam->hasBias();
}

int OpFullConnection::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  outputs[0]->SetFormat(Format_NCHW);
  auto xShape = inputs[0]->GetDims();
  auto wShape = inputs[1]->GetDims();

  if ((axis < 1) || (axis > xShape.size())) {
    MS_PRINT_ERROR("The input axis of FullConnection Op is invalid!");
    exit(EXIT_FAILURE);
  }

  if ((hasBias && (inputs.size() != 3)) || ((!hasBias) && (inputs.size() != 2))) {
    MS_PRINT_ERROR("FullConnectionShapeInfer not support input size[%zu], hasBias[%d] ", inputs.size(), hasBias);
    exit(EXIT_FAILURE);
  }

  // x:[M,K] w:[N,K] b:[N]
  size_t nAxes = xShape.size();
  int newK = 1;
  for (size_t i = axis; i < nAxes; i++) {
    newK *= xShape[i];
  }

  if (newK != wShape[1]) {
    MS_PRINT_ERROR("The weight tensors is invalid in shape!");
    MS_PRINT_ERROR("The x1ShapeSize: %zu", inputs[0]->GetDims().size());
    exit(EXIT_FAILURE);
  }

  if (hasBias) {
    auto bShape = inputs[2]->GetDims();
    if (wShape[0] != bShape[0]) {
      MS_PRINT_ERROR("The input tensors is invalid for inner product in shape!");
      MS_PRINT_ERROR("The w[%lld], bias[%lld]", (long long)wShape[0], (long long)bShape[0]);
      exit(EXIT_FAILURE);
    }
  }

  Vector<int64_t> outShape(xShape);
  outShape.resize(axis + 1);
  outShape[axis] = wShape[0];
  outputs[0]->SetDims(outShape);

  return RET_OK;
}

OpBase *FullConnectionCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    auto op = new (std::nothrow) FullyConnectFp32(inputs, outputs, opDef, ctx, desc);
    if (op == nullptr) {
      MS_LOGE("new fullyconnect return nullptr");
      return nullptr;
    }
    auto ret = op->InferShape(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpFullyConnectFp32 InferShape Failed");
      return nullptr;
    }
    ret = op->Init(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpFullyConnectFp32 Init Failed");
      return nullptr;
    }
    return op;
  }
  return nullptr;
}

REG_OP(kCPU, OpT_FullConnection, FullConnectionCreate)
}  // namespace predict_c
}  // namespace mindspore