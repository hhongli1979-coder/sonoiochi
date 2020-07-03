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

#include "approximate.h"
#include "csrc/op_registry.h"

namespace mindspore {
namespace predict_c {

template <typename T>
OpBase *ApproximateOpCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpApproximate<T>> op(new (std::nothrow) OpApproximate<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("OpApproximate create Failed");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpApproximate InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpApproximate Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *ApproximateCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  auto data_type = inputs[0]->GetDataType();
  MS_LOGD("create floor div or mod op. type[%d]", data_type);

  switch (data_type) {
    case DataType_DT_FLOAT: {
      return ApproximateOpCreate<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT8: {
      return ApproximateOpCreate<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
#ifdef MS_USE_FP16
    case DataType_DT_FLOAT16: {
      return ApproximateOpCreate<float16_t>(inputs, outputs, opDef, ctx, desc);
    }
#endif
    default: {
      MS_LOGE("Unsupported dataType: %d", data_type);
    }
  }
  return nullptr;
}

REG_OP(kCPU, OpT_Ceil, ApproximateCreate)
REG_OP(kCPU, OpT_Floor, ApproximateCreate)
REG_OP(kCPU, OpT_Round, ApproximateCreate)
}  // namespace predict_c
}  // namespace mindspore
