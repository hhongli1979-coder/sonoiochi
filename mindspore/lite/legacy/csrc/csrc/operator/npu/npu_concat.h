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

#ifndef MS_NPU_OP_CONCAT
#define MS_NPU_OP_CONCAT

#include "csrc/op.h"
#include "graph/op/all_ops.h"
#include "csrc/operator/cpu/common/op_base.h"
namespace mindspore {
namespace predict_c {
class NPUOpConcat : public OpBase {
#define kConcatOutputNum 1

 public:
  NPUOpConcat(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc);

  ~NPUOpConcat() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);

  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) ;

  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  const Vector<Unique_ptr<ge::Operator>> &geInputs);
  Unique_ptr<ge::Operator> GetNpuOp() { return geConcat; };

 protected:
  Unique_ptr<ge::op::Concat> geConcat{nullptr};
  Vector<Unique_ptr<ge::Operator>> geInputs_;
  int inputsNum = 0;
  int32_t axis;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_CONCAT
