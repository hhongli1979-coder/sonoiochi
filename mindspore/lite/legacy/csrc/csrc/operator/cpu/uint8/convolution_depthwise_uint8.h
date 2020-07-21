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

#ifndef PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_DEPTHWISE_UINT8_H
#define PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_DEPTHWISE_UINT8_H

#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"

#include "csrc/op.h"
#include "csrc/op_common.h"
#include "operator/cpu/common/convolution_base.h"

namespace mindspore {
namespace predict_c {
class ConvolutionDepthwiseUint8 : public ConvBase {
 public:
  ConvolutionDepthwiseUint8(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                            const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc);
  ~ConvolutionDepthwiseUint8() override;
  STATUS SetQuantParam(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  void GetBorder();
  void ComputeBorder(uint8_t *dstZ, const int16_t *srcZ, const int16_t *weightDZ, int L, int T, int R, int B,
                     const int32_t *biasData);
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int DoExecute(int tId);

  struct QuantConvolutionParameter {
    size_t kw;
    size_t kh;
    size_t weightYStep;
    size_t dilateXStep;
    size_t dilateYStep;
    size_t strideXStep;
    int32_t outputMultiplier;
    int32_t outputShiftBefore;
    int32_t outputShiftAfter;
    int32_t outputOffset;
    int32_t outputActivationMin;
    int32_t outputActivationMax;
  };

 private:
  int64_t l, t, r, b;
  int64_t dstYStep, srcYStep, weightZStep;
  float inputScale;
  int32_t inputZeroPoint;
  float filterScale;
  int32_t filterZeroPoint;
  double outputScale;
  int32_t outputZeroPoint;
  int16_t *tWeight = nullptr;
  int32_t *mBias = nullptr;
  Tensor *tempBuffer = nullptr;
  QuantConvolutionParameter *quantParameter = nullptr;
  uint8_t *dstOrigin, *srcOrigin;
  int threadNumber;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_DEPTHWISE_UINT8_H
