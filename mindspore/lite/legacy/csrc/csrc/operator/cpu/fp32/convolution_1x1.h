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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_CONVOLUTION_1x1_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_CONVOLUTION_1x1_H_

#include "cinclude/tensor.h"
#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "inner_context.h"
#include "csrc/op_common.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/operator/cpu/common/matrix_multiplication.h"
#include "csrc/operator/cpu/creator/convolution.h"

namespace mindspore {
namespace predict_c {
#define CALSTEP_SLIDE CONVOLUTION_TILED_NUMBER
#define SIZE_OF_FLOAT (sizeof(float))

class Convolution1x1 : public OpConv {
 public:
  Convolution1x1(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc);
  virtual ~Convolution1x1();
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int DoExecute(int taskId);

 private:
  int calMaxRec = 0;
  int calStep = 0;
  int outSize = 0;
  int inSize = 0;
  bool bPreTrans = 0;
  bool bCalByOut = 0;

  float *inputPtr;
  float *outputPtr = nullptr;

  Tensor *inWeight = nullptr;
  Tensor *inBias = nullptr;
  Tensor *inInput = nullptr;
  Tensor *inOutput = nullptr;

  void InitParms();
  int InitBiasWeight(const Vector<Tensor *> &inputs);
  int InitInTensor();
  int PreInputTrans();
  int DoPreInputTrans(const float *srcInputPtr, float *inputPtr) const;
  int DoExecuteByOutSizeByCalStep(int startPos);
  int DoExecuteByocC4SizeByCalStep(int startPos);
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_X86_CONVOLUTION_1x1_H_
