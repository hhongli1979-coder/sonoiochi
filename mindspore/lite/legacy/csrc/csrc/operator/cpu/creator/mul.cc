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

#include "mul.h"
#include "csrc/op_registry.h"
#include "common_c/common.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {
OpBase *MulCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                  const InnerContext *ctx, const OpDesc &desc) {
  MS_ASSERT(inputs.size() == kArithOpInputNum);
  auto inTensor0 = inputs.at(kArithOpInputTensorIndex0);
  MS_ASSERT(inTensor0 != nullptr);
  DataType dataType = inTensor0->GetDataType();
  OpBase *op = nullptr;
  switch (dataType) {
    case DataType_DT_INT32: {
      op = new (std::nothrow) OpMul<int32_t>(inputs, outputs, opDef, ctx, desc);
    } break;
    case DataType_DT_FLOAT: {
      if (opDef.quantType() == QuantType_WeightQuant) {
        if (RestoreMulWeight(opDef, inputs[1]) != RET_OK) {
          MS_LOGE("restore batchmatmul's filter from int8 to float failed!");
          return nullptr;
        }
      }
      op = new (std::nothrow) OpMul<float>(inputs, outputs, opDef, ctx, desc);
    } break;
    case DataType_DT_UINT32: {
      op = new (std::nothrow) OpMul<uint32_t>(inputs, outputs, opDef, ctx, desc);
    } break;
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
  if (op == nullptr) {
    MS_LOGE("new OpMul return nullptr");
    return nullptr;
  }
  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpMul InferShape Failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("OpMul Init Failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_Mul, MulCreate)
}  // namespace predict_c
}  // namespace mindspore