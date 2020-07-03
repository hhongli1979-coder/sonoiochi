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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_RSQRT_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_RSQRT_FP32_H_

#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/rsqrt.h"

namespace mindspore {
namespace predict_c {
class RsqrtFp32 : public OpRsqrt {
 public:
  RsqrtFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
            const InnerContext *ctx, const OpDesc &desc);
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int DoExecute(int tash_id);
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    run_format_ = inputs[0]->GetFormat();
    data_size_ = inputs[0]->GetElementSize();
    thread_stride_ = data_size_ / thread_count_;
    return RET_OK;
  }

 private:
  int thread_count_, data_size_, thread_stride_;
  Format run_format_;
  float *input_ptr_, *output_ptr_;
};

}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_MATMUL_FP32_H_
