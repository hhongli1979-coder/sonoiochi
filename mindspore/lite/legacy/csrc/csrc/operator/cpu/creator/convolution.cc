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

#include "csrc/operator/cpu/uint8/convolution_uint8.h"
#include "csrc/operator/cpu/fp32/convolution_1x1.h"
#include "csrc/operator/cpu/fp32/convolution_3x3.h"
#include "csrc/operator/cpu/fp32/convolution_winogard.h"
#include "csrc/operator/cpu/fp32/convolution_common.h"
#ifdef MS_USE_FP16
#include "csrc/operator/cpu/fp16/convolution_float16.h"
#endif

namespace mindspore {
namespace predict_c {
OpConv::OpConv(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
               const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpConv");
}

ConvolutionCommon *CreateConvCommon(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                    const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvolutionCommon> op(new ConvolutionCommon(inputs, outputs, opDef, ctx, desc));
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("ConvolutionCommon init failed");
    op.reset();
    return nullptr;
  }
  return op.release();
}

//Convolution1x1 *CreateConv1x1(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
//                              const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
//  std::unique_ptr<Convolution1x1> op(new Convolution1x1(inputs, outputs, opDef, ctx, desc));
//  if (op->Init(inputs, outputs) != RET_OK) {
//    MS_LOGD("Convolution1x1 init failed");
//    op.reset();
//    return nullptr;
//  }
//  return op.release();
//}
//
//Convolution3x3 *CreateConv3x3(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
//                              const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
//  std::unique_ptr<Convolution3x3> op(new Convolution3x3(inputs, outputs, opDef, ctx, desc));
//  if (op->Init(inputs, outputs) != RET_OK) {
//    MS_LOGE("Convolution3x3 init failed");
//    op.reset();
//    return nullptr;
//  }
//  return op.release();
//}

//ConvolutionWinograd *CreateConvWinograd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
//                                        const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc, int unit) {
//  std::unique_ptr<ConvolutionWinograd> op(new ConvolutionWinograd(inputs, outputs, opDef, ctx, desc, unit));
//  if (op->Init(inputs, outputs) != RET_OK) {
//    MS_LOGE("ConvolutionWinograd init failed");
//  }
//  return op.release();
//}

ConvolutionUint8 *CreateQuantConv(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                  const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  // std::unique_ptr<ConvolutionUint8Opt> op(new ConvolutionUint8Opt(inputs, outputs, opDef, ctx, desc));
  std::unique_ptr<ConvolutionUint8> op(new ConvolutionUint8(inputs, outputs, opDef, ctx, desc));
  if (op->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("ConvolutionUint8 init failed");
  }
  return op.release();
}

#ifdef MS_USE_FP16
ConvolutionFloat16 *CreateFp16Conv(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                   const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvolutionFloat16> conv_fp16(new ConvolutionFloat16(inputs, outputs, opDef, ctx, desc));
  if (conv_fp16->Init(inputs, outputs) != RET_OK) {
    MS_LOGE("convolution Float16 init failed");
    return nullptr;
  }
  return conv_fp16.release();
}
#endif

OpBase *Conv2DCreate(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                     const InnerContext *ctx, const OpDesc &desc) {
  // TODO if Group =1, return false;

  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore conv's filter from int8 to float failed!");
      return nullptr;
    }
  }

  auto conv = new ConvolutionCommon(inputs, outputs, opDef, ctx, desc);
  conv->InferShape(inputs, outputs);  // todo checkout ret
  delete conv;

  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create quant-conv2D op.");
    auto op = CreateQuantConv(inputs, outputs, opDef, ctx, desc);
    return op;
  }

#ifdef MS_USE_FP16
  if (ctx->supportFP16 == true) {
    MS_LOGD("create conv fp16 op");
    auto op = CreateFp16Conv(inputs, outputs, opDef, ctx, desc);
    if (op != nullptr) {
      return op;
    }
  }
#endif

  const Conv2D *parameter = opDef.attr_as_Conv2D();
//  if (parameter->kernelH() == 1 && parameter->kernelW() == 1) {
//    MS_LOGD("create Conv1x1 op");
//    auto op = CreateConv1x1(inputs, outputs, opDef, ctx, desc);
//    return op;
//  }

//  if (WinogradUtils::IfUseWinograd(parameter)) {
//    MS_LOGD("go into ConvWinograd");
//    auto unit = WinogradUtils::ChooseWinogradUnit(&opDef, inputs, outputs, ctx->threadNum);
//    if (unit <= 1) {
//      MS_LOGD("unit <= 1, create ConvCommon op");
//      auto op = CreateConvCommon(inputs, outputs, opDef, ctx, desc);
//      return op;
//    }
//    if (parameter->kernelW() == 3 && parameter->kernelH() == 3 && unit <= 4) {
//      MS_LOGD("create Conv3x3 op,%s", opDef.name()->c_str());
//      auto op = CreateConv3x3(inputs, outputs, opDef, ctx, desc);
//      return op;
//    }
//    MS_LOGD("create ConvWinogad op,%s", opDef.name()->c_str());
//    auto op = CreateConvWinograd(inputs, outputs, opDef, ctx, desc, unit);
//    return op;
//  } else {
//    MS_LOGD("Can not use winograd, create ConvCommon op");
//    auto op = CreateConvCommon(inputs, outputs, opDef, ctx, desc);
//    return op;
//  }
  auto op = CreateConvCommon(inputs, outputs, opDef, ctx, desc);
  return op;
}

REG_OP(kCPU, OpT_Conv2D, Conv2DCreate)
}  // namespace predict_c
}  // namespace mindspore
