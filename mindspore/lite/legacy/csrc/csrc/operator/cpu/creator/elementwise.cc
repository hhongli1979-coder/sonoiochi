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

#include "elementwise.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {

template <typename T>
OpElementwise<T> *ElementWiseCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                    const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpElementwise<T>> op(new (std::nothrow) OpElementwise<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create Elementwise Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("Elementwise InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("Elementwise init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ElementWiseOpCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  auto data_type = inputs[0]->GetDataType();
  MS_LOGD("create floor div or mod op. type[%d]", data_type);

  switch (data_type) {
    case DataType_DT_FLOAT: {
      return ElementWiseCreate<float>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", data_type);
    }
  }

  return nullptr;
}

REG_OP(kCPU, OpT_Sin, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Cos, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Log, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Abs, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Exp, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Sqrt, ElementWiseOpCreate)
REG_OP(kCPU, OpT_Square, ElementWiseOpCreate)
}  // namespace predict_c
}  // namespace mindspore