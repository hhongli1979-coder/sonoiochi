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

#include "floor_div_mod.h"
#include "csrc/op_registry.h"
#include "csrc/operator/cpu/fp32/floor_div_mod_fp32.h"

namespace mindspore {
namespace predict_c {

template <typename T>
FloorDivModFp32<T> *FloorDivModFp32Create(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                          const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<FloorDivModFp32<T>> op(new (std::nothrow) FloorDivModFp32<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create float32 Floor div or mod Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 Floor div or mod InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 Floor div or mod init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *FloorDivModCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {

  auto data_type = inputs[0]->GetDataType();
  MS_LOGD("create floor div or mod op. type[%d]", data_type);

  switch (data_type) {
    case DataType_DT_FLOAT: {
      return FloorDivModFp32Create<float>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", data_type);
    }
  }

  return nullptr;
}

REG_OP(kCPU, OpT_FloorDiv, FloorDivModCreate)
REG_OP(kCPU, OpT_FloorMod, FloorDivModCreate)
}  // namespace predict_c
}  // namespace mindspore