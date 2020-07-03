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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_CONVOLUTION_BASE_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_CONVOLUTION_BASE_H_

#include <float.h>
#include <math.h>
#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include "csrc/op.h"
#include "inner_context.h"
#include "op_base.h"
#include "csrc/op_common.h"
#include "op_func_comm.h"
#include "op_base.h"
#include "schema_c/op_generated.h"
#include "schema_c/ms_generated.h"

namespace mindspore {
namespace predict_c {
class ConvBase : public OpBase {
  typedef void (*POSTFUNCTION)(float *dst, const float *bias, size_t planeNumber, size_t biasNumber);

 public:
  ConvBase(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
           const InnerContext *ctx, const OpDesc &desc);
  ~ConvBase() override = default;

  int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override { return RET_OK; };

  POSTFUNCTION getPostFunction() const;

  static void reorderWeight(float *destBuffer, const float *source, int64_t depth, int64_t outputCount,
                            int64_t kernelSize, float *cache);

 protected:
  void SetConv2DParam(const OpDef &opDef);
  void SetDepthwiseConv2DParam(const OpDef &opDef);
  void SetDeDepthwiseConv2DParam(const OpDef &opDef);
  void SetDeConv2DParam(const OpDef &opDef);

  static constexpr int kConv2dInputNum = 3;
  const Conv2D *conv2Dparams = nullptr;
  const DeConv2D *deConv2Dparams = nullptr;
  const DepthwiseConv2D *depthwiseConv2D = nullptr;
  const DeDepthwiseConv2D *deDwConv2Dparams = nullptr;

  ActivationType activationType;
  PadMode padMode;

  int threadCount;

  int64_t kernelH;
  int64_t kernelW;
  int64_t strideW;
  int64_t strideH;
  int64_t dilateW;
  int64_t dilateH;
  int64_t padW;
  int64_t padH;
  int64_t orgpadW;
  int64_t orgpadH;
  Tensor *input;
  int64_t inputBatch;
  int64_t inputWidth;
  int64_t inputHeight;
  int64_t inputChannel;
  int64_t inputC4;

  Tensor *output;
  int64_t outputBatch;
  int64_t outputWidth;
  int64_t outputHeight;
  int64_t outputChannel;
  int64_t outputC4;

  Tensor *weight;
  float *biasPtr = nullptr;

  ConvBase::POSTFUNCTION postFunction;
  const InnerContext *ctx_;
};
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_CONVOLUTION_BASE_H_
