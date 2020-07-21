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

#include "matmul.h"
#include "csrc/operator/cpu/fp32/matmul_fp32.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpMatMul::OpMatMul(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
    : OpBase() {
  MS_LOGD("buildin ops: OpMatMul");
  auto params = opDef.attr_as_MatMul();
  MS_ASSERT(params != nullptr);
  transposeA = params->transposeA();
  transposeB = params->transposeB();
}

int OpMatMul::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != KMatMulInputNum) {
    MS_LOGE("OpMatMul should have %d inputs, actual : %zu", KMatMulInputNum, inputs.size());
    return RET_ERROR;
  }
  auto xShape = inputs[0]->GetDims();
  auto wShape = inputs[1]->GetDims();
  if (xShape.size() < 2) {
    MS_LOGE("OpMatMul's input0 should have at least 2 dims, actual : %zu", xShape.size());
    return RET_ERROR;
  }
  if (wShape.size() < 2) {
    MS_LOGE("OpMatMul's input1 should have at least 2 dims, actual : %zu", wShape.size());
    return RET_ERROR;
  }

  if (transposeA) {
    auto tmp = xShape[xShape.size() - 1];
    xShape[xShape.size() - 1] = xShape[xShape.size() - 2];
    xShape[xShape.size() - 2] = tmp;
  }

  if (transposeB) {
    auto tmp = wShape[wShape.size() - 1];
    wShape[wShape.size() - 1] = wShape[wShape.size() - 2];
    wShape[wShape.size() - 2] = tmp;
  }

  auto yShapeSize = std::max(xShape.size(), wShape.size());
  Vector<int64_t> yShape(yShapeSize);
  yShape = xShape;
  yShape[yShapeSize - 1] = wShape[wShape.size() - 1];
  outputs[0]->SetDims(yShape);
  return RET_OK;
}

OpBase *CreateFp32Matmul(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<MatMulFp32> op(new MatMulFp32(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("new MatMulFp32 return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("MatMulFp32 InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("MatMulFp32 Init Failed");
    return nullptr;
  }
  return op.release();
}

int MatMalConstNode(const OpDef &opDef, const Vector<Tensor *> &inputs) {
  if (opDef.quantType() != QuantType_WeightQuant) {
    return RET_OK;
  }
  MS_LOGI("MatMal Const Node");
  auto input0 = inputs[0];
  auto input1 = inputs[1];
  if (input0->GetData() != nullptr) {
    auto ret = RestoreMulWeight(opDef, input0);
    if (ret != RET_OK) {
      MS_LOGE("RestoreMulWeight input0 failed!");
      return ret;
    }
  }

  if (input1->GetData() != nullptr) {
    auto ret = RestoreMulWeight(opDef, input1);
    if (ret != RET_OK) {
      MS_LOGE("RestoreMulWeight input1 failed!");
      return ret;
    }
  }

  return RET_OK;
}

OpBase *MatMulCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    MS_LOGD("create fp32 matmul op.");

    auto ret = MatMalConstNode(opDef, inputs);
    if (ret != RET_OK) {
      MS_LOGE("MatMalConstNode failed!");
      return nullptr;
    }

    auto op = CreateFp32Matmul(inputs, outputs, opDef, ctx, desc);
    return op;
  }
  return nullptr;
}
REG_OP(kCPU, OpT_MatMul, MatMulCreate)
}  // namespace predict_c
}  // namespace mindspore