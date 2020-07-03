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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_RANGE_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_RANGE_H_


#include "cinclude/ms_collection.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"

namespace mindspore {
namespace predict_c {
class OpRange : public OpBase {
 public:
  OpRange(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
          const InnerContext *ctx, const OpDesc &desc);

  ~OpRange() override = default;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  void DoRange(Tensor *outTensor) {
    MS_ASSERT(outTensor != nullptr);
    void *outData = outTensor->GetData();
    auto castedOutData = static_cast<T *>(outData);
    size_t index = 0;
    for (size_t i = start; i < limit; i += delta) {
      castedOutData[index++] = T(i);
    }
  }

 protected:
  int32_t start = 0;
  int32_t limit;
  int32_t delta = 1;
  DataType dType;
  FmkType fmk;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_RANGE_H_
