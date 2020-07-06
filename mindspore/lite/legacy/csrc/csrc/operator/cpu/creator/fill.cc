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

#include <algorithm>
#include "csrc/operator/cpu/creator/fill.h"
#include "common_c/common.h"
#include "csrc/op_common.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
template <typename T>
int OpFill<T>::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(inputs.at(0)->GetNDim() == 1 && inputs.at(0)->GetElementSize() == 1);
  auto fillData = inputs.at(0);
  auto outTensor = outputs.front();

  MS_ASSERT(dims.size() == outTensor->GetNDim());

  auto srcData = static_cast<T *>(fillData->GetData());
  auto dstData = static_cast<T *>(outTensor->GetData());
  std::fill(dstData, dstData + outTensor->GetElementSize(), srcData[0]);

  return RET_OK;
}

template <typename T>
int OpFill<T>::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto inFormat = inputs.at(0)->GetFormat();

  Vector<int64_t> outShape(dims.size());
  for (size_t i = 0; i < outShape.size(); i++) {
    outShape[i] = dims[i];
  }

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(inFormat);
  outputs.front()->SetDataType(inputs.at(0)->GetDataType());
  return RET_OK;
}

template <typename T>
OpFill<T> *CreateFill(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpFill<T>> op(new (std::nothrow) OpFill<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create OpFill Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("OpFill InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("OpFill init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *OpFillCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  DataType dataType = inputs.at(0)->GetDataType();
  switch (dataType) {
    case DataType_DT_UINT8: {
      return CreateFill<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return CreateFill<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreateFill<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return CreateFill<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return CreateFill<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_Fill, OpFillCreate);
}  // namespace predict_c
}  // namespace mindspore
