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

#ifndef MINDSPORE_CONVOLUTION_3X3_H
#define MINDSPORE_CONVOLUTION_3X3_H

#include "cinclude/tensor.h"

#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "inner_context.h"
#include "csrc/op_common.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/operator/cpu/creator/convolution.h"

namespace mindspore {
namespace predict_c {
class Convolution3x3 : public OpConv {
 public:
  Convolution3x3(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                 const InnerContext *ctx, const OpDesc &desc);

  ~Convolution3x3() override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  void Compute(int tId, int tileStart);
  void PostCompute(int tId);

 protected:
  void InputUnitTransform(const float *srcPtr, float *dstPtr, size_t inputStep);
  void OutputUnitTransform(const float *srcPtr, float *dstPtr, size_t outputStep);
  void WeightUnitTransform(const float *srcKernel, float *dstKernel, int offestX, int offestY) const;

  void InputTransform(int xIndex, int computeUnit, const float *srcInput, float *dstInput, float *blockPtr);
  void OutputTransform(int xIndex, int computeUnit, const float *srcOutput, float *dstOutput, float *blockPtr);
  void WeightTransform(float *reorderedWeight, const float *weightPtr);

  void Multi(int computeUnit, int start, int end, const float *inputPtr, const float *weight, float *outputPtr) const;
  void ConcurrencyMulti(int computeUnit, const float *inputPtr, const float *weight, float *outputPtr);
  void FreeConvolution3x3();

 private:
  String impl;
  Tensor *inWeight = nullptr;
  Tensor *inBias = nullptr;
  Tensor *tiledBuffer = nullptr;

  const Tensor *originWeightTensor;

  int64_t wUnit = 0;
  int64_t hUnit = 0;
  int64_t totalCount = 0;

  int64_t tileStep = 0;
  int64_t tileEnd = 0;

  float *inputPtr = nullptr;
  float *outputPtr = nullptr;

  int InitWeightBias(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int InitInTensor(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MINDSPORE_CONVOLUTION_3X3_H
