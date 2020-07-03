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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_UNIQUE_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_UNIQUE_H_

#include "csrc/op.h"

namespace mindspore {
namespace predict_c {
class OpUnique : public OpBase {
 public:
  OpUnique(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpUnique() = default;

  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return RET_OK;
  }

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  template <typename T>
  int UniqueRun(const Vector<mindspore::predict_c::Tensor *> &inputs,
                const Vector<mindspore::predict_c::Tensor *> &outputs);

  static const int uniqueInputNum = 1;
  static const int uniqueInputDim = 1;
  static const int uniqueOutputNum = 2;
  String name;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_UNIQUE_H_
