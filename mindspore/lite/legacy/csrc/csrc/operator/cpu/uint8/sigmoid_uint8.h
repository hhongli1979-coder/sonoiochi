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

#ifndef PREDICT_SRC_OPERATOR_CPU_UINT8_SIGMOID_UINT8_H
#define PREDICT_SRC_OPERATOR_CPU_UINT8_SIGMOID_UINT8_H

#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/activation.h"

namespace mindspore {
namespace predict_c {
class SigmoidUint8 : public OpActivation {
 public:
  SigmoidUint8(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc);
  ~SigmoidUint8() override = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  int32_t inputZeroPoint;
  int inputMultiplier;
  int inputLeftShift;
  int inputRangeRadius;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_UINT8_SIGMOID_UINT8_H
