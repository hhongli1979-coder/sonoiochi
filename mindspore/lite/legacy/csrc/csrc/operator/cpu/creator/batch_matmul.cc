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

#include "batch_matmul.h"
#include "fp32/batch_matmul_fp32.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpBatchMatMul::OpBatchMatMul(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpBase() {
  MS_LOGD("buildin ops: OpBatchMatMul");
  auto params = opDef.attr_as_BatchMatMul();
  MS_ASSERT(params != nullptr);
  transposeA = params->transposeA();
  transposeB = params->transposeB();
}

int OpBatchMatMul::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() != KMatMulInputNum) {
    MS_LOGE("OpBatchMatMul should have %d inputs, actual : %zu", KMatMulInputNum, inputs.size());
    return RET_ERROR;
  }
  auto xShape = inputs[0]->GetDims();
  auto wShape = inputs[1]->GetDims();
  if (xShape.size() < 3) {
    MS_LOGE("OpBatchMatMul's input0 should have at least 3 dims, actual : %zu", xShape.size());
    return RET_ERROR;
  }
  if (wShape.size() < 3) {
    MS_LOGE("OpBatchMatMul's input1 should have at least 3 dims, actual : %zu", wShape.size());
    return RET_ERROR;
  }

  if (xShape.size() != wShape.size()) {
    MS_LOGE("OpBatchMatMul's input1 should have the same dims as input2, actual : %zu vs. %zu", xShape.size(),
            wShape.size());
    return RET_ERROR;
  }

  for (int i = 0; i < xShape.size() - 2; ++i) {
    if (xShape[i] != wShape[i]) {
#if defined(__arm__)
      MS_LOGE("OpBatchMatMul's dimensions must be equal, actual : %lld vs. %lld", xShape[i], wShape[i]);
#else
      MS_LOGE("OpBatchMatMul's dimensions must be equal, actual : %ld vs. %ld", xShape[i], wShape[i]);
#endif
      return RET_ERROR;
    }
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

OpBase *BatchMatMulCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    if (opDef.quantType() == QuantType_WeightQuant) {
      if (RestoreMulWeight(opDef, inputs[1]) != RET_OK) {
        MS_LOGE("restore batchmatmul's filter from int8 to float failed!");
        return nullptr;
      }
    }
    MS_LOGD("Create fp32 pooling.");
    auto op = new (std::nothrow) BatchMatMulFp32(inputs, outputs, opDef, ctx, desc);
    if (op == nullptr) {
      MS_LOGE("new matmul return nullptr");
      return nullptr;
    }
    auto ret = op->InferShape(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpMatmul InferShape Failed");
      return nullptr;
    }
    ret = op->Init(inputs, outputs);
    if (ret != RET_OK) {
      MS_LOGE("OpMatmul Init Failed");
      return nullptr;
    }
    return op;
  }
  return nullptr;
}
REG_OP(kCPU, OpT_BatchMatMul, BatchMatMulCreate)
}  // namespace predict_c
}  // namespace mindspore