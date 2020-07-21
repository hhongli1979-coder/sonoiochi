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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_ADDN_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_ADDN_FP32_H_

#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/inner_context.h"
#include "csrc/operator/cpu/creator/addn.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_base.h"

using namespace std;
namespace mindspore {
namespace predict_c {

class AddNFp32 : public OpAddN {
 public:
  AddNFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef, const InnerContext *ctx,
           const OpDesc &desc)
      : OpAddN(inputs, outputs, opDef, ctx, desc) {
    thread_count_ = ctx->threadNum;
  };
  virtual ~AddNFp32() = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int DoExecute(int task_id);

 private:
  Format run_format_;
  float *in_ptr1, *in_ptr2, *out_ptr;
  int thread_count_, thread_stride_;
  int input_size_, element_size_, element_c4_;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_ADDN_FP32_H_
