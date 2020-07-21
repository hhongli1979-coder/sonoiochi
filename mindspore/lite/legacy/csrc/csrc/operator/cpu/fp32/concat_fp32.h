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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_CONCAT_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_CONCAT_FP32_H_

#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/inner_context.h"
#include "csrc/operator/cpu/creator/concat.h"
#include "csrc/operator/cpu/common/op_base.h"

using namespace std;
namespace mindspore {
namespace predict_c {
class ConcatFp32 : public OpConcat {
 public:
  ConcatFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
             const InnerContext *ctx, const OpDesc &desc);
  virtual ~ConcatFp32() = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  // NC4HW4
  int concatBatch(const Vector<Tensor *> inputs, Tensor *output);
  int concatChannel(const Vector<Tensor *> inputs, Tensor *output);
  int concatHeight(const Vector<Tensor *> inputs, Tensor *output);
  int concatWidth(const Vector<Tensor *> inputs, Tensor *output);

  // common
  int commonConcat(const Vector<Tensor *> inputs, Tensor *output);
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_CONCAT_FP32_H_
