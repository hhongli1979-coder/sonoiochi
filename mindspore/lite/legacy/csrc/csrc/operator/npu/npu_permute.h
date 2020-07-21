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

#ifndef MS_NPU_OP_PERMUTE
#define MS_NPU_OP_PERMUTE

#include "cinclude/ms_collection.h"
#include "graph/attr_value.h"
#include "csrc/op.h"
#include "operator/cpu/creator/permute.h"

namespace mindspore {
namespace predict_c {
class NPUOpPermute : public OpPermute {
 public:
  NPUOpPermute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc);

  ~NPUOpPermute() override = default;
  int InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                 const Vector<mindspore::predict_c::Tensor *> &outputs);
  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  Unique_ptr<ge::Operator> GetNpuOp() override;
  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  const Vector<Unique_ptr<ge::Operator>> &geInputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_ERROR; }

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  Unique_ptr<ge::op::Permute> npuOp{nullptr};
  Vector<Unique_ptr<ge::Operator>> npuInputs;
  ge::AttrValue::LIST_INT npuOrder;
};
}  // namespace predict_c
}  // namespace mindspore
#endif