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

#include "minmax.h"
#include "csrc/op_registry.h"


namespace mindspore {
namespace predict_c {
template <typename T>
OpMinMax<T>::OpMinMax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc)
    : OpArithmetic<T>(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpMinMax");
  opType = GetOpType(opDef);
}

template <typename T>
OpMinMax<T> *CreateMinMax(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpMinMax<T>> op(new (std::nothrow) OpMinMax<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create minimum or maximum op Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("minimum or maximum op InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("minimum or maximum op init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *MinMaxCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  auto dataType = inputs[0]->GetDataType();

  switch (dataType) {
    case DataType_DT_UINT8: {
      return CreateMinMax<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return CreateMinMax<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreateMinMax<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return CreateMinMax<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return CreateMinMax<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_Minimum, MinMaxCreate)
REG_OP(kCPU, OpT_Maximum, MinMaxCreate)
}  // namespace predict_c
}  // namespace mindspore
