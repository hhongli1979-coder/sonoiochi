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

#include "logical_and_or.h"
#include "csrc/op_registry.h"

#include "csrc/operator/cpu/common/arithmetic_op.h"

namespace mindspore {
namespace predict_c {
template <typename T>
OpLogicalAndOr<T>::OpLogicalAndOr(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                  const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpArithmetic<T>(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpLogicalAndOr");
  opType = GetOpType(opDef);
}

template <typename T>
T OpLogicalAndOr<T>::ElementCal(T a, T b) {
  bool ina = (bool)a;
  bool inb = (bool)b;
  bool output;
  if (opType == OpT_LogicalAnd) {
    output = ina & inb;
  }
  if (opType == OpT_LogicalOr) {
    output = ina | inb;
  }
  return (T)output;
}

template <typename T>
OpLogicalAndOr<T> *CreateLogicalAndOr(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                      const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpLogicalAndOr<T>> op(new (std::nothrow) OpLogicalAndOr<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create logical_and or logical_or Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE(" logical_and or logical_or InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE(" logical_and or logical_or init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *LogicalAndOrCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto dataType = inputs[0]->GetDataType();

  switch (dataType) {
    case DataType_DT_UINT8: {
      return CreateLogicalAndOr<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return CreateLogicalAndOr<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreateLogicalAndOr<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return CreateLogicalAndOr<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return CreateLogicalAndOr<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_LogicalAnd, LogicalAndOrCreate)
REG_OP(kCPU, OpT_LogicalOr, LogicalAndOrCreate)
}  // namespace predict_c
}  // namespace mindspore
