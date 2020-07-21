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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_ARGMINMAX_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_ARGMINMAX_FP32_H_

#include <float.h>
#include "cinclude/ms_collection.h"
#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/argminmax.h"
#include "csrc/operator/cpu/common/op_base.h"

using namespace std;
namespace mindspore {
namespace predict_c {
using sortElementT = tuple<int, float>;
#define element_index(ele) (get<0>(ele))
#define element_value(ele) (get<1>(ele))
auto compMax = [](const sortElementT &a, const sortElementT &b) -> int {
  float va = element_value(a);
  float vb = element_value(b);
  return va > vb;
};
auto compMin = [](const sortElementT &a, const sortElementT &b) -> int {
  float va = element_value(a);
  float vb = element_value(b);
  return va < vb;
};

class ArgMinMaxFp32 : public OpArgMinMax {
 public:
  ArgMinMaxFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc)
      : OpArgMinMax(inputs, outputs, opDef, ctx, desc) {}
  virtual ~ArgMinMaxFp32() = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; }

 private:
  int real_axis_, out_count_ = 1, axis_count_, in_count_ = 1;
  Tensor *input;
  Tensor *output;
  int ArgMinMaxForNC4HW();
  int ArgMinMaxForComm();
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_ARGMINMAX_FP32_H_
