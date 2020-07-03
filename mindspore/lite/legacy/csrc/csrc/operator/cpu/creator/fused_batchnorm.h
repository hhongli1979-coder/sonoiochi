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

#ifndef MS_OP_FUSED_BATCHNORM_H
#define MS_OP_FUSED_BATCHNORM_H

#include "csrc/op.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {

class OpFusedBatchNorm : public OpBase {
 public:
  OpFusedBatchNorm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc);
  virtual ~OpFusedBatchNorm() = default;

  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  template <typename T>
  int FusedBatchNormRun(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);

  float epsilon;
  int64_t batch;
  int64_t channel;
  int64_t unit;
  static constexpr int kFusedBatchNormInputNum = 5;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MS_OP_FUSED_BATCHNORM_H
