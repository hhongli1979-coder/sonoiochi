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

#ifndef PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_DEPTHWISE_H_
#define PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_DEPTHWISE_H_

#include <float.h>
#include <math.h>
#include <algorithm>
#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include "csrc/op.h"

#include "inner_context.h"
#include "csrc/op_common.h"
#include "schema_c/op_generated.h"
#include "csrc/op_registry.h"
#include "schema_c/ms_generated.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "csrc/operator/cpu/common/op_float4.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/operator/cpu/creator/convolution_depthwise.h"

namespace mindspore {
namespace predict_c {
class ConvolutionDepthwise : public OpConvDw {
 public:
  ConvolutionDepthwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                       const InnerContext *ctx, const OpDesc &desc);
  ~ConvolutionDepthwise() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  virtual void Compute(int tId);

 private:
  void ComputeBorder(float *dst_z, const float *src_z, const float *weight_dz, int64_t L, int64_t T, int64_t R,
                     int64_t B) const;

 protected:
  void InitBorder();
  virtual void InitBiasWeight(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
  virtual void InitParameters();

  Tensor *reorderedWeight = nullptr;

  int mThreadNum = -1;
  const char *name;

  // compute param
  int64_t dst_z_step;
  int64_t src_z_step;
  int64_t dst_y_step;
  int64_t src_y_step;
  int64_t dilateY_step;
  int64_t dilateX_step;
  int64_t weight_z_step;

  // border params
  int64_t left = 0;
  int64_t top = 0;
  int64_t right = 0;
  int64_t bottom = 0;
};

class ConvolutionDepthwise3x3 : public ConvolutionDepthwise {
 public:
  ConvolutionDepthwise3x3(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                          const InnerContext *ctx, const OpDesc &desc)
      : ConvolutionDepthwise(inputs, outputs, opDef, ctx, desc){};
  virtual ~ConvolutionDepthwise3x3();
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

  virtual void Compute(int tId) override;
  void ComputeTop(float *outputZ, float *kernelZ, float *cacheLine[3]);
  void ComputeMid(float *inputZ, float *outputZ, float *kernelZ, float *cacheLine[3]);
  void ComputeBottom(float *outputZ, float *kernelZ, float *cacheLine[3]);

 protected:
  void InitBiasWeight(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  void InitParameters() override;

 private:
  Tensor *mCacheLine = nullptr;
  int mSourceStartX = 0;
  int mSourceEndX = 0;

  int64_t channelC4;
  int64_t initSize;
  int owUnit;

  float *kernelOrigin;

  int middelYStart;
  int middelYEnd;
  int maxKernelH;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_FP32_CONVOLUTION_DEPTHWISE_H_
