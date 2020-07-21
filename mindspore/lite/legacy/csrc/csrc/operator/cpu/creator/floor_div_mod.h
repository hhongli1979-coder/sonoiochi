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

#include "csrc/operator/cpu/common/arithmetic_op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {
template <typename T>
class OpFloorDivMod : public OpArithmetic<T> {
 public:
  OpFloorDivMod(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc)
      : OpArithmetic<T>(inputs, outputs, opDef, ctx, desc) {
    op_type_ = GetOpType(opDef);
    MS_LOGD("buildin ops: %d", op_type_);
  };
  ~OpFloorDivMod() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpArithmetic<T>::InferShape(inputs, outputs);
  };
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; };
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    return OpArithmetic<T>::Execute(inputs, outputs);
  };

 protected:
  OpT op_type_;
  T ElementCal(T a, T b) override { return ((op_type_ == OpT_FloorMod) ? fmod(a, b) : floor(a / b)); }
};

}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_CREATOR_FLOOR_DIV_MOD_H_
