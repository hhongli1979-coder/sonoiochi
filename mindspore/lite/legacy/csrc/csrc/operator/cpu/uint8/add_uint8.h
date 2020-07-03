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

#ifndef PREDICT_SRC_OPERATOR_CPU_UINT8_ADD_UINT8_H
#define PREDICT_SRC_OPERATOR_CPU_UINT8_ADD_UINT8_H

#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/inner_context.h"
#include "csrc/operator/cpu/creator/add.h"
#include "csrc/operator/cpu/common/fixed_point.h"

namespace mindspore {
namespace predict_c {
class AddUint8 : public OpAdd<uint8_t> {
 public:
  AddUint8(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  virtual ~AddUint8()  = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int DoExecute(int tId);

 private:
  int threadCount;
  int input1Offset;
  int input2Offset;
  int outputOffset;
  float input1Scale;
  float input2Scale;
  float outputScale;
  int input1Multiplier;
  int input2Multiplier;
  int outputMultiplier;
  int input1Shift;
  int input2Shift;
  int outputShift;
  int outputActivationMin, outputActivationMax;
  int leftShiftResult1, leftShiftResult2;
  int rightShift1, rightShift2;
  int leftShiftOut, rightShiftOut;
  int64_t outputChannels, size, countUnit;
  uint8_t *input1Data, *input2Data, *outputData;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_UINT8_ADD_UINT8_H
