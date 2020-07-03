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

#ifndef MINDSPORE_CONVOLUTION_WINOGARD_H
#define MINDSPORE_CONVOLUTION_WINOGARD_H

#include "cinclude/tensor.h"

#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "inner_context.h"
#include "csrc/op_common.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/matrix.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/operator/cpu/common/winograd_utils.h"
#include "csrc/operator/cpu/creator/convolution.h"

namespace mindspore {
namespace predict_c {
class ConvolutionWinograd : public OpConv {
 public:
  ConvolutionWinograd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc, int unit);
  ~ConvolutionWinograd() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  void GetMatrixG();
  int SetTiledBuffer();
  int SetTransformBuffer();
  int SetTransWeight();
  Tensor *MallocTransWeight(Tensor *source, int icUnit, int ocUnit);
  void TransformWeight(Tensor *weightDest, const Tensor *source);
  Tensor *MatrixGenerator(int64_t height, int64_t width);
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  void Compute(int tId);

 protected:
  void InputTransform(int xIndex, int computeUnit, float *_srcOrigin, float *midBuffer0, float *midBuffer1);
  void Multi(int xC, const float *_srcOrigin, float *_dstOrigin);
  void OutputTransform(int xIndex, int xC, const float *_dstOrigin, float *midBuffer0, float *midBuffer1);

 private:
  String impl;
  const Tensor *originWeight;

  Tensor *transWeight = nullptr;
  Tensor *mBias = nullptr;
  Tensor *tiledBuffer = nullptr;

  Tensor *matrixG = nullptr;
  Tensor *matrixGT = nullptr;

  Tensor *transformMidBuffer = nullptr;

  WinogradUtils::TransFunc inputTransform;
  WinogradUtils::TransFunc outputTransform;

  float *inputPtr = nullptr;
  float *outputPtr = nullptr;

  int64_t srcUnit = 0;
  int64_t srcUnit2 = 0;
  int64_t dstUnit = 0;
  int64_t wUnit = 0;
  int64_t hUnit = 0;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // MINDSPORE_CONVOLUTION_WINOGARD_H
