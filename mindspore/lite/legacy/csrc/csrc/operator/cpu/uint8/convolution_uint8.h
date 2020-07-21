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

#ifndef PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_UINT8_H
#define PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_UINT8_H

#include <dlfcn.h>
#include "cinclude/tensor.h"
#include "inner_context.h"
#include "cinclude/errorcode.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"
#include "common_c/mslog.h"
#include "csrc/op.h"
#include "csrc/op_common.h"
#include "operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/creator/convolution.h"

namespace mindspore {
namespace predict_c {
typedef void (*GEMM_FUNC)(int32_t *dst, const int8_t *src, const int8_t *weight, size_t src_depth_quad, size_t dst_step,
                          size_t dst_depth_qua, const int32_t *inputSummerd);
class ConvolutionUint8 : public OpConv {
 public:
  ConvolutionUint8(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc);
  ~ConvolutionUint8() override;
  virtual void SetIm2colParam();
  STATUS SetQuantParam(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  virtual void InitWeightBias(const Vector<Tensor *> &inputs);
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  void SetC4WeightBias(const Vector<Tensor *> &inputs);
  virtual int DoExecute(int tId);

  struct QuanParameter {
    int32_t outputMultiplier;
    int32_t outputShiftBefore;
    int32_t outputShiftAfter;
    int32_t outputActivationMin;
    int32_t outputActivationMax;
    int32_t outputOffset;
    int32_t filterOffset;
    int32_t inputOffset;
    int32_t offsetAdd;
  };

  struct Im2ColParameter {
    int64_t padX;
    int64_t padY;
    int64_t dilateX;
    int64_t dilateY;
    int64_t strideX;
    int64_t strideY;
    int64_t kernelX;
    int64_t kernelY;
    int64_t inputC4;
    int64_t kernelCountUnit;
    int64_t iw;
    int64_t ih;
    int64_t ow;
    int64_t oh;
  };

 protected:
    FmkType fmk;
  float inputScale;
  int32_t inputZeroPoint;
  float filterScale;
  int32_t filterZeroPoint;
  double outputScale;
  int32_t outputZeroPoint;
  Tensor *colBuff = nullptr;
  Tensor *tempBuffer = nullptr;
  Tensor *tempDstBuffer = nullptr;
  Tensor *tempInputSum = nullptr;

  // Reorder as N/4 (HW(C/4))/2 N4 C8
  Tensor *tWeight = nullptr;
  Tensor *reOrderWeight = nullptr;
  int32_t *biasData = nullptr;

  QuanParameter *quanParameter = nullptr;
  Im2ColParameter *im2ColParamter = nullptr;
  bool fastMode;
  uint8_t *inputOrigin, *outputOrigin;
  int8_t *weightOrigin;
  int kernelCountUnit, outputCount, outputCountTile;

 private:
  int DST_XUNIT = 4;
  bool support_optimize_ops_ = false;
  GEMM_FUNC gemm_func = nullptr;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_UINT8_CONVOLUTION_UINT8_H
