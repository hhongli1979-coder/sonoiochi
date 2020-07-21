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

#include <src/operator/cpu/fp32/sparse_to_dense_fp32.h>
#include "sparse_to_dense.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
OpSparseToDense::OpSparseToDense(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("buildin ops: OpSparseToDense");
}

int OpSparseToDense::InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                               const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() >= 1);
  auto outputShapeTensor = inputs[1];
  auto outputShapeData = (int32_t *)outputShapeTensor->GetData();
  Vector<int64_t> outputShape;
  for (int i = 0; i < outputShapeTensor->GetElementSize(); i++) {
    outputShape.emplace_back(outputShapeData[i]);
  }
  outputs[0]->SetDims(outputShape);
  outputs[0]->SetFormat(inputs[0]->GetFormat());
  return RET_OK;
}

OpBase *SparseToDenseCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto *op = new (std::nothrow) SparseToDenseFp32(inputs, outputs, opDef, ctx, desc);
  if (op == nullptr) {
    MS_LOGE("new OpSparseToDense return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSparseToDense InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpSparseToDense Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_SparseToDense, SparseToDenseCreate)
}  // namespace predict_c
}  // namespace mindspore