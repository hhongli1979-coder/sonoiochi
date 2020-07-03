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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_DEPTHWISE_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_DEPTHWISE_H_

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
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/op_base.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"

namespace mindspore {
namespace predict_c {
class DeConvolutionDepthwise : public ConvBase {
 public:
  DeConvolutionDepthwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc);
  ~DeConvolutionDepthwise() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;

 private:
  int64_t outSize;
  int64_t inSize;
  int64_t kSize;

  int64_t left;
  int64_t top;
  int64_t right;
  int64_t botton;

  float *biasPtr = nullptr;
  Tensor *inWeight = nullptr;

  void PreInit(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, Vector<Tensor *> &newIn,
               Vector<Tensor *> &newOut);
  void Compute(float *dstOrigin, float *srcOrigin);
  void DoCompute(float *srcPtr, float *weightPtr, float *dsrPtr, int64_t startW, int64_t startH, int64_t endW,
                 int64_t endH);
  int InitParams(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs);
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_DEPTHWISE_H_
