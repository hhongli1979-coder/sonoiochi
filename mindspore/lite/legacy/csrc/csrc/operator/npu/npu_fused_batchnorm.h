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
#if USE_HIAI_DDK
#ifndef MS_NPU_OP_FUSED_BATCHNORM_H
#define MS_NPU_OP_FUSED_BATCHNORM_H

#include "csrc/op.h"
#include "operator/cpu/creator/fused_batchnorm.h"

namespace mindspore {
namespace predict_c {
class NPUOpFusedBatchNorm : public OpFusedBatchNorm {
 public:
  NPUOpFusedBatchNorm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc);

  ~NPUOpFusedBatchNorm() override = default;

  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  Unique_ptr<ge::Operator> GetNpuOp() override;
  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  const Vector<Unique_ptr<ge::Operator>> &geInputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_ERROR; }

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  Unique_ptr<ge::op::BatchNormExt2> geOp{nullptr};
  Vector<Unique_ptr<ge::Operator>> geInputs_;
  float epsilon = 0.00001;  // eg. epsilon=0.001
  float momentum = 0.9;
  int spatial = 1;
};
}  // namespace predict_c
}  // namespace mindspore
#endif
#endif
