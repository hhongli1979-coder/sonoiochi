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
#include "csrc/operator/cpu/creator/one_hot.h"
#include "common_c/common.h"
#include "csrc/op_common.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {

template <typename T>
void DoOneHot(int depth, int outerSize, int innerSize, const int *indices, const Tensor *onValueTensor,
              const Tensor *offValueTensor, Tensor *outputTensor) {
  const T onValue = static_cast<T *>(onValueTensor->GetData())[0];
  const T offValue = static_cast<T *>(offValueTensor->GetData())[0];
  T *outputPtr = static_cast<T *>(outputTensor->GetData());

  for (int i = 0; i < outerSize; ++i) {
    for (int j = 0; j < depth; ++j) {
      for (int k = 0; k < innerSize; ++k) {
        auto index = indices[i * innerSize + k];
        if (index == j) {
          *outputPtr = onValue;
        } else {
          *outputPtr = offValue;
        }
        outputPtr++;
      }
    }
  }

  return;
}

template <typename T>
int OpOneHot<T>::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_ASSERT(inputs.size() == 4);
  MS_ASSERT(outputs.size() == 1);
  auto indiceTensor = inputs.at(0);
  auto depthTensor = inputs.at(1);
  auto onValueTensor = inputs.at(2);
  auto offValueTensor = inputs.at(3);
  auto outTensor = outputs.front();

  if (axis == -1) {
    axis = indiceTensor->GetNDim();
  }

  auto depth = static_cast<int *>(depthTensor->GetData());
  int outerSize = 1;
  for (int i = 0; i < axis; ++i) {
    outerSize *= indiceTensor->GetDims()[i];
  }
  const int innerSize = indiceTensor->GetElementSize() / outerSize;
  auto indicesPtr = static_cast<int32_t *>(indiceTensor->GetData());

  DoOneHot<T>(*depth, outerSize, innerSize, indicesPtr, onValueTensor, offValueTensor, outTensor);

  return RET_OK;
}

template <typename T>
int OpOneHot<T>::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto indiceTensor = inputs.at(0);
  auto depthTensor = inputs.at(1);
  auto onValueTensor = inputs.at(2);
  auto inFormat = indiceTensor->GetFormat();

  auto depth = static_cast<int32_t *>(depthTensor->GetData());
  auto inputShape = inputs[0]->GetDims();

  Vector<int64_t> outShape(inputShape);
  outShape.push_back(static_cast<int64_t>(*depth));

  outputs.front()->SetDims(outShape);
  outputs.front()->SetFormat(inFormat);
  outputs.front()->SetDataType(onValueTensor->GetDataType());
  return RET_OK;
}

template <typename T>
OpOneHot<T> *CreateOneHot(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<OpOneHot<T>> op(new (std::nothrow) OpOneHot<T>(inputs, outputs, opDef, ctx, desc));
  if (op == nullptr) {
    MS_LOGE("create OpOneHot Failed");
    return nullptr;
  }
  if (op->InferShape(inputs, outputs) != RET_OK) {
    MS_LOGE("OpOneHot InferShape Failed");
    return nullptr;
  }
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("OpOneHot init failed");
    return nullptr;
  }
  return op.release();
}

OpBase *OpOneHotCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc) {
  auto onValueTensor = inputs.at(2);
  DataType dataType = onValueTensor->GetDataType();
  switch (dataType) {
    case DataType_DT_UINT8: {
      return CreateOneHot<uint8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT32: {
      return CreateOneHot<int32_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_FLOAT: {
      return CreateOneHot<float>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_INT8: {
      return CreateOneHot<int8_t>(inputs, outputs, opDef, ctx, desc);
    }
    case DataType_DT_UINT32: {
      return CreateOneHot<uint32_t>(inputs, outputs, opDef, ctx, desc);
    }
    default: {
      MS_LOGE("Unsupported dataType: %d", dataType);
      return nullptr;
    }
  }
}

REG_OP(kCPU, OpT_OneHot, OpOneHotCreate);
}  // namespace predict_c
}  // namespace mindspore
