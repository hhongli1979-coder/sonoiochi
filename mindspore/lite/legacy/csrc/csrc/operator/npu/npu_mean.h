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
#ifndef MS_NPU_OP_MEAN
#define MS_NPU_OP_MEAN

#include "cinclude/ms_collection.h"
#include "graph/attr_value.h"
#include "csrc/op.h"
#include "csrc/operator/cpu/creator/mean.h"
#include "operator/npu/npu_op_common.h"

namespace mindspore {
namespace predict_c {
class NPUOpMean : public OpMean {
 public:
  NPUOpMean(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
            const InnerContext *ctx, const OpDesc &desc);

  ~NPUOpMean() override = default;
  int InferShape(const Vector<mindspore::predict_c::Tensor *> &inputs,
                 const Vector<mindspore::predict_c::Tensor *> &outputs);
  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  Unique_ptr<ge::Operator> GetNpuOp() override;
  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  const Vector<Unique_ptr<ge::Operator>> &geInputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_ERROR; }

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  Unique_ptr<ge::op::ReduceSum> npuOpReduce{nullptr};
  Unique_ptr<ge::op::Scale> npuOpScale{nullptr};
  Vector<Unique_ptr<ge::Operator>> npuInputs;
};
}  // namespace predict_c
}  // namespace mindspore
#endif
#endif