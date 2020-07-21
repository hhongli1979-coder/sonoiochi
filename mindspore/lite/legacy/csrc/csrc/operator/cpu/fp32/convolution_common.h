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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_COMMON_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_COMMON_H_

#include <float.h>
#include <math.h>
#include <functional>

#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"
#include "csrc/op.h"
#include "csrc/op_common.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/creator/convolution.h"

namespace mindspore {
namespace predict_c {
class ConvolutionCommon : public OpConv {
  typedef void (*POSTFUNCTION)(float *dst, const float *bias, size_t planeNumber, size_t biasNumber);

 public:
  ConvolutionCommon(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                    const InnerContext *ctx, const OpDesc &desc);
  ~ConvolutionCommon() override;

  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  void GetBorder(int &left, int &right, int &top, int &bottom) const;
  void ComputeBorder(int left, int top, int right, int bottom, float *srcPtr, float *dstZPtr,
                     const float *weightZPtr) const;
  void Img2colGemm(const int tId);
  void SlidingWindow(const int tId);
  void Compute(const int tId);
  void PostCompute(const int tId);

 protected:
  static constexpr int kConv2dInputNum = 3;
  String impl;
  Tensor *reorderedWeight = nullptr;
  Tensor *tiledBuffer = nullptr;
  float *weightPtr = nullptr;

  int64_t inC4Block;
  int64_t outC4Block;
  int64_t outputSize;

  int64_t weightYStep;
  int64_t weightIcZStep;
  int64_t weightOcZStep;

  int64_t dilateWStep;
  int64_t dilateHStep;
  int64_t strideWStep = 0;

  bool useSlidingWindow = false;

  int InitWeightBias(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  int InitInTensor(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_COMMON_H_
