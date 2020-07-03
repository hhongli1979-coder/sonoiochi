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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_LOGICAL_NOT_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_LOGICAL_NOT_H_

#include "csrc/op.h"

#include "csrc/operator/cpu/common/self_arithmetic_op.h"

namespace mindspore {
namespace predict_c {
template <typename T>
class OpLogicalNot : public OpSelfArithmetic<T> {
 public:
  OpLogicalNot(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc)
      : OpSelfArithmetic<T>(inputs, outputs, opDef, ctx, desc) {
    MS_LOGD("buildin ops: OpLogicalNot");
  }
  virtual ~OpLogicalNot() = default;

  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpSelfArithmetic<T>::Execute(inputs, outputs);
  }
  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpSelfArithmetic<T>::Init(inputs, outputs);
  }

 protected:
  T ElementCal(T a) override;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_LOGICAL_NOT_H_
