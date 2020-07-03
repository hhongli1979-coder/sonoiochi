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

#ifndef MINDSPORE_PREDICT_STACK_H
#define MINDSPORE_PREDICT_STACK_H


#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"

namespace mindspore {
namespace predict_c {
#define kStackOutputNum 1

class OpStack : public OpBase {
 public:
  OpStack(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
          const InnerContext *ctx, const OpDesc &desc);

  ~OpStack() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  STATUS DoStack(Vector<void *> &inDatas, void *outData, size_t inShapeSize) {
    Vector<T *> castedInDatas;
    for (size_t i = 0; i < inDatas.size(); i++) {
      void* inData = inDatas[i];
      MS_ASSERT(inData != nullptr);
      castedInDatas.emplace_back(static_cast<T *>(inData));
    }
    MS_ASSERT(outData != nullptr);

    size_t chunkSize;
    if (axis == 0) {
      chunkSize = inShapeSize;
    } else {
      chunkSize = inStrides[axis - 1];
    }
    size_t loopSize = inShapeSize / chunkSize;
    size_t inDataIdx = 0;
    size_t outDataIdx = 0;
    T *castedOutData = static_cast<T *>(outData);
    for (size_t i = 0; i < loopSize; i++) {
      for (size_t j = 0; j < n; j++) {
        (void)memcpy(castedOutData + outDataIdx, castedInDatas.at(j) + inDataIdx, chunkSize * sizeof(T));
        outDataIdx += chunkSize;
      }
      inDataIdx += chunkSize;
    }
    return RET_OK;
  }

 protected:
  int32_t axis;
  int32_t n;
  String name = "";
  Vector<size_t> inStrides;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_STACK_H
