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

#ifndef MS_NPU_OP_CONVOLUTION_DEPTHWISE
#define MS_NPU_OP_CONVOLUTION_DEPTHWISE

#include <float.h>
#include <math.h>
#include <functional>

#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/common/convolution_base.h"

#include "graph/op/all_ops.h"
#include "operator/npu/npu_op_common.h"

namespace mindspore {
namespace predict_c {
class NPUDepthwiseConv2D : public ConvBase {
 public:
  NPUDepthwiseConv2D(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc);
  ~NPUDepthwiseConv2D() override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int InitNpuOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  Unique_ptr<ge::Operator> GetNpuOp() override;
  void SetInputOp(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  const Vector<Unique_ptr<ge::Operator>> &geInputs) override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 protected:
  Unique_ptr<ge::op::ConvolutionDepthwise> geConvDep{nullptr};
  Vector<Unique_ptr<ge::Operator>> geInputs_;
  Unique_ptr<ge::op::BiasAdd> geBiasAdd{nullptr};
  Unique_ptr<ge::op::Activation> geAct{nullptr};

  Unique_ptr<ge::Operator> outOp{nullptr};
  bool hasBias = false;
};
}  // namespace predict_c
}  // namespace mindspore
#endif
