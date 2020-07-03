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

#include "less_equal.h"

namespace mindspore {
namespace predict_c {

template <typename T>
OpBase *LessEqualOpCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpLessEqual<T>> op(new (std::nothrow) OpLessEqual<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("OpLessEqual create Failed");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLessEqual InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpLessEqual Init Failed");
    return nullptr;
  }
  return op.release();
}

OpBase *LessEqualCreat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc) {
  MS_LOGD("create fp32 add op.");
  MS_ASSERT(inputs.size() == kArithOpInputNum);
  auto inTensor0 = inputs.at(kArithOpInputTensorIndex0);
  MS_ASSERT(inTensor0 != nullptr);
  DataType dataType = inTensor0->GetDataType();

  switch (dataType) {
    case DataType_DT_UINT8: {
      return LessEqualOpCreate<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return LessEqualOpCreate<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return LessEqualOpCreate<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return LessEqualOpCreate<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return LessEqualOpCreate<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_LessEqual, LessEqualCreat);
}  // namespace predict_c
}  // namespace mindspore
