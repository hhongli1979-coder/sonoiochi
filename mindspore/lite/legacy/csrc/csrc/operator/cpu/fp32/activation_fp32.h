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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_ACTIVATION_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_ACTIVATION_FP32_H_

#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/activation.h"
#include "csrc/operator/cpu/common/op_base.h"

using namespace std;
namespace mindspore {
namespace predict_c {
class ActivationFp32 : public OpActivation {
 public:
  ActivationFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc)
      : OpActivation(inputs, outputs, opDef, ctx, desc) {
    thread_count_ = ctx->threadNum;
  };
  virtual ~ActivationFp32() = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;  // { return RET_OK; };
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; };
  int DoExecute(const int tId);

 private:
  int thread_count_, total_count_, thread_stride_;
  float *input_ptr_, *output_ptr_;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_ACTIVATION_FP32_H_
