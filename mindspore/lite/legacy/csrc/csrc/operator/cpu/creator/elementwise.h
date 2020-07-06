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

#ifndef PREDICT_SRC_OPERATOR_CPU_CREATOR_FLOOR_DIV_MOD_H_
#define PREDICT_SRC_OPERATOR_CPU_CREATOR_FLOOR_DIV_MOD_H_

#include "csrc/op.h"

#include "csrc/operator/cpu/common/self_arithmetic_op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
template <typename T>
class OpElementwise : public OpSelfArithmetic<T> {
 public:
  OpElementwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc)
      : OpSelfArithmetic<T>(inputs, outputs, opDef, ctx, desc) {
    op_type_ = GetOpType(opDef);
  };
  ~OpElementwise() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpSelfArithmetic<T>::InferShape(inputs, outputs);
  };

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    if (op_type_ != OpT_Sin && op_type_ != OpT_Cos && op_type_ != OpT_Log && op_type_ != OpT_Abs &&
        op_type_ != OpT_Exp && op_type_ != OpT_Square && op_type_ != OpT_Sqrt) {
      return RET_ERROR;
    }
    return OpSelfArithmetic<T>::Init(inputs, outputs);
  };

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpSelfArithmetic<T>::Execute(inputs, outputs);
  };

 protected:
  OpT op_type_;
  T ElementCal(T a) override {
    if (op_type_ == OpT_Sin) {
      return sin(a);
    } else if (op_type_ == OpT_Cos) {
      return cos(a);
    } else if (op_type_ == OpT_Log) {
      return log(a);
    } else if (op_type_ == OpT_Abs) {
      return fabs(a);
    } else if (op_type_ == OpT_Exp) {
      return exp(a);
    } else if (op_type_ == OpT_Square) {
      return pow(a, 2);
    } else if (op_type_ == OpT_Sqrt) {
      return sqrt(a);
    }
    return 0;
  }
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_FLOOR_DIV_MOD_H_
