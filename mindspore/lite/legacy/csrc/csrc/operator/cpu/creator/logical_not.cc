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

#include "logical_not.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {
template <typename T>
T OpLogicalNot<T>::ElementCal(T a) {
  return (T)(!((bool)a));
}

template <typename T>
OpBase *LogicalNotOpCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpLogicalNot<T>> op(new (std::nothrow) OpLogicalNot<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("OpLogicalNot create Failed");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLogicalNot InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLogicalNot Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *LogicalNotCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  auto dataType = inputs[0]->GetDataType();

  switch (dataType) {
    case DataType_DT_UINT8: {
      return LogicalNotOpCreate<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return LogicalNotOpCreate<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return LogicalNotOpCreate<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return LogicalNotOpCreate<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return LogicalNotOpCreate<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_LogicalNot, LogicalNotCreate)
}  // namespace predict_c
}  // namespace mindspore
