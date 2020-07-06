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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_SOFTMAX_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_SOFTMAX_FP32_H_

#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/inner_context.h"
#include "csrc/operator/cpu/creator/softmax.h"
#include "csrc/operator/cpu/common/op_base.h"

using namespace std;
namespace mindspore {
namespace predict_c {
class SoftmaxFp32 : public OpSoftmax {
 public:
  SoftmaxFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc)
      : OpSoftmax(inputs, outputs, opDef, ctx, desc) {
    thread_count_ = ctx->threadNum;
  }
  ~SoftmaxFp32() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 public:
  int SoftMax1(int task_id);
  int CommSoftMax1(int task_id);
  int CommSoftMax2(int task_id);
  int CommSoftMax3(int task_id);

 private:
  int CommSoftMax();

 private:
  int thread_count_, real_axis_, batch_size_, in_size_, axis_size_, out_size_;
  int out_step_, total_size_, devide_size_, devide_num_;
  float *src_ptr_, *dst_ptr_;
  float *in_max_ptr, *in_sum_ptr;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_SOFTMAX_FP32_H_
