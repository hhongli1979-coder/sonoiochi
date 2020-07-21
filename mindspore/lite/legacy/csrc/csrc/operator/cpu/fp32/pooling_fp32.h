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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_POOLING_FP32_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_POOLING_FP32_H_

#include <float.h>
#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/creator/pooling.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_float4.h"
#ifdef MNN_USE_NEON
#include <arm_neon.h>
#endif

using namespace std;
namespace mindspore {
namespace predict_c {
class PoolingFp32 : public OpPooling {
 public:
  PoolingFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
              const InnerContext *ctx, const OpDesc &desc);
  virtual ~PoolingFp32() = default;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int DoExecute(const int tId);

 private:
  int threadCount;
  Tensor *input, *output;
  int32_t inPadRight, inPadLeft, inPadUp, inPadDown;
  int32_t padWidth, padHeight;
  int32_t inputHeight, inputWidth, inputStep4, inputSize4, strideInputStep4;
  int32_t outputHeight, outputWidth, outputStep4, outputSize4;

  int PoolingAvg(const float *inPtr, float *outPtr);
  int PoolingMax(const float *inPtr, float *outPtr);
  void DoPoolingAvg(const float *channelInput, float *offsetOutput, int iw, int ih);
  void DoPoolingMax(const float *channelInput, float *offsetOutput, int iw, int ih);
  void InitParam();
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_POOLING_FP32_H_
