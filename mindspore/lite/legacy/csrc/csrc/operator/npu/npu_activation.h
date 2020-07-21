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

#ifndef MS_NPU_OP_ACTIVATION
#define MS_NPU_OP_ACTIVATION

#include "csrc/op.h"
#include "operator/cpu/creator/activation.h"

namespace mindspore {
namespace predict_c {
class NPUOpActivation : public OpActivation {
 public:
  NPUOpActivation(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                  const InnerContext *ctx, const OpDesc &desc);
  NPUOpActivation(ActivationType activationType_, String &name);

  ~NPUOpActivation() override = default;

  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  Unique_ptr<ge::Operator> GetNpuOp() override;
  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
           const Vector<Unique_ptr<ge::Operator>> &geInputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_ERROR; }

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  Unique_ptr<ge::op::Activation> geAct{nullptr};
  ActivationType activationType_;
  float negativeSlope;
};
}  // namespace predict_c
}  // namespace mindspore
#endif