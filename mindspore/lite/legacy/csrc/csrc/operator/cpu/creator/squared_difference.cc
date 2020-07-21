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

#include "squared_difference.h"

namespace mindspore {
namespace predict_c {

template <typename T>
OpSquaredDifference<T> *CreatSquaredDifference(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpSquaredDifference<T>> op(new (std::nothrow) OpSquaredDifference<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create float32 squared difference Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 squared difference InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 squared difference init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *SquaredDifferenceCreat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("create fp32 squared difference op.");
  MS_ASSERT(inputs.size() == kArithOpInputNum);
  auto inTensor0 = inputs.at(kArithOpInputTensorIndex0);
  MS_ASSERT(inTensor0 != nullptr);
  DataType dataType = inTensor0->GetDataType();
  switch (dataType) {
    case DataType_DT_INT32: {
      return CreatSquaredDifference<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreatSquaredDifference<float>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_SquaredDifference, SquaredDifferenceCreat);
}  // namespace predict_c
}  // namespace mindspore
