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

#ifndef MS_OP_GATHER_H
#define MS_OP_GATHER_H

#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class OpGather : public OpBase {
 public:
  OpGather(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpGather() = default;

  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_OK;
  }

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  STATUS DoGather(Tensor *inTensor, Tensor *indicesTensor, Tensor *outTensor);
  static const int inputNum = 2;
  int axis = 0;
  int batchDim = 0;
  String name;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_GATHER_H
