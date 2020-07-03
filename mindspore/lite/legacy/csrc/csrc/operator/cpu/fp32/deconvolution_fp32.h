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

#ifndef PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_H_
#define PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_H_

#include "csrc/op.h"
#include "csrc/op_registry.h"
#include "csrc/operator/cpu/common/convolution_base.h"
#include "csrc/operator/cpu/common/matrix_multiplication.h"

namespace mindspore {
namespace predict_c {
class DeconvolutionFp32 : public ConvBase {
 public:
  DeconvolutionFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                const InnerContext *ctx, const OpDesc &desc);
  ~DeconvolutionFp32() override;
  int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) override;
  void DoExecute(int tId, float *inputPtr, float *weightAddr, float *colBufferPtr);
  void DoPostExecute(int tId, float *colBufferPtr, float *outputPtr);

 private:
  Tensor *tempColTotalBuffer = nullptr;
  Tensor *cache = nullptr;
  Tensor *inWeight = nullptr;
  Tensor *bias = nullptr;
  const int maxDepth = 5;
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_X86_DECONVOLUTION_H_
