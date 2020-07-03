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

#ifndef PREDICT_SRC_OPERATOR_CPU_COMMON_SELF_ARITHMETIC_OP_H_
#define PREDICT_SRC_OPERATOR_CPU_COMMON_SELF_ARITHMETIC_OP_H_

#include "op.h"
#include "csrc/op_common.h"
#include "csrc/runtime/runtime_api.h"
#include "csrc/operator/cpu/common/op_base.h"

namespace mindspore {
namespace predict_c {

int SelfArithmeticFp32Run(int task_id, TVMParallelGroupEnv *penv, void *cdata);
int SelfArithmeticUint8Run(int task_id, TVMParallelGroupEnv *penv, void *cdata);

template <typename T>
class OpSelfArithmetic : public OpBase {
 public:
  OpSelfArithmetic(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc) {
    this->name = opDef.name()->data();
    thread_count_ = ctx->threadNum;
  }
  ~OpSelfArithmetic() override = default;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    data_type_ = inputs[0]->GetDataType();
    run_format_ = inputs[0]->GetFormat();
    data_size_ = inputs[0]->GetElementSize();
    thread_stride_ = UP_DIV(data_size_, thread_count_);
    return RET_OK;
  }
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override {
    PreExecute(inputs, outputs, run_format_);
    in = inputs[0]->GetData();
    out = outputs[0]->GetData();

    switch (data_type_) {
      case DataType_DT_FLOAT: {
        LiteBackendParallelLaunch(SelfArithmeticFp32Run, this, thread_count_);
        break;
      }
      case DataType_DT_UINT8: {
        LiteBackendParallelLaunch(SelfArithmeticUint8Run, this, thread_count_);
        break;
      }
      default: {
        MS_LOGE("invalid type for self_arithmetic op: %d", data_type_);
        return RET_ERROR;
      }
    }

    PostExecute(inputs, outputs, run_format_);
    return RET_OK;
  }

 protected:
  virtual T ElementCal(T a) = 0;
  DataType data_type_;

 public:
  void DoCalculate(int task_id) {
    auto in_ptr = static_cast<T *>(in);
    auto out_ptr = static_cast<T *>(out);

    for (size_t i = task_id * thread_stride_; i < data_size_; i++) {
      out_ptr[i] = ElementCal(in_ptr[i]);
    }
    return;
  }

 private:
  void *in, *out;
  int thread_count_, thread_stride_, data_size_;
  Format run_format_;
};

}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_COMMON_SELF_ARITHMETIC_OP_H_
