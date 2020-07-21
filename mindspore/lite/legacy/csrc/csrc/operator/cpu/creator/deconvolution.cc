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

#include "deconvolution.h"
#include "csrc/operator/cpu/fp32/deconvolution_fp32.h"
#ifdef MS_USE_FP16
#include "csrc/operator/cpu/fp16/deconvolution_float16.h"
#endif

namespace mindspore {
namespace predict_c {
Deconvolution::Deconvolution(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {}

#ifdef MS_USE_FP16
DeconvolutionFloat16 *CreateFp16Deconv(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<DeconvolutionFloat16> deconv_fp16(new DeconvolutionFloat16(inputs, outputs, opDef, ctx, desc));
  if (deconv_fp16->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("convolution Float16 init failed");
    return nullptr;
  }
  return deconv_fp16.release();
}
#endif

OpBase *DeConvCreator(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                      const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore deconv's filter from int8 to float failed!");
      return nullptr;
    }
  }
  auto deconv = new Deconvolution(inputs, outputs, opDef, ctx, desc);
  auto ret = deconv->InferShape(inputs, outputs);
  delete deconv;

  if (RET_OK != ret) {
    MS_LOGD("DeConv infer shape failed");
    return nullptr;
  }

#ifdef MS_USE_FP16
  if (ctx->supportFP16 == true) {
    MS_LOGD("create DeConv fp16 op");
    auto op = CreateFp16Deconv(inputs, outputs, opDef, ctx, desc);
    if (op != nullptr) {
      return op;
    }
  }
#endif

  auto op = new Deconvolution(inputs, outputs, opDef, ctx, desc);
  return op;
}

#ifdef MS_USE_FP16
REG_OP(kCPU, OpT_DeConv2D, DeConvCreator)
#else
REG_OP(kCPUInferShape, OpT_DeConv2D, DeConvCreator)
#endif
}  // namespace predict_c
}  // namespace mindspore
