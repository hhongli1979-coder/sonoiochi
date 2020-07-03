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

#include "add.h"
#include "csrc/operator/cpu/uint8/add_uint8.h"
#include "csrc/operator/cpu/fp32/add_fp32.h"

namespace mindspore {
namespace predict_c {
AddUint8 *CreateQuantAdd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<AddUint8> op(new AddUint8(inputs, outputs, opDef, ctx, desc));
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("AddUint8 InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("AddUint8 init failed");
    return nullptr;
  }
  return op.release();
}

template <typename T>
AddFp32<T> *CreateFp32Add(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<AddFp32<T>> op(new (std::nothrow) AddFp32<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create float32 add Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 add InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("float32 add init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *AddCreat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create uint8 add op.");
    auto op = CreateQuantAdd(inputs, outputs, opDef, ctx, desc);
    return op;
  } else {
    MS_LOGD("create fp32 add op.");
    MS_ASSERT(inputs.size() == kArithOpInputNum);
    auto inTensor0 = inputs.at(kArithOpInputTensorIndex0);
    MS_ASSERT(inTensor0 != nullptr);
    DataType dataType = inTensor0->GetDataType();
    switch (dataType) {
      case DataType_DT_UINT8: {
        return CreateFp32Add<uint8_t>(inputs, outputs, opDef, ctx, desc);
      }
      case DataType_DT_INT32: {
        return CreateFp32Add<int32_t>(inputs, outputs, opDef, ctx, desc);
      }
      case DataType_DT_FLOAT: {
        return CreateFp32Add<float>(inputs, outputs, opDef, ctx, desc);
      }
      case DataType_DT_INT8: {
        return CreateFp32Add<int8_t>(inputs, outputs, opDef, ctx, desc);
      }
      case DataType_DT_UINT32: {
        return CreateFp32Add<uint32_t>(inputs, outputs, opDef, ctx, desc);
      }
      default: {
        MS_LOGE("Unsupported dataType: %d", dataType);
        return nullptr;
      }
    }
  }
}

REG_OP(kCPU, OpT_Add, AddCreat);
}  // namespace predict_c
}  // namespace mindspore
