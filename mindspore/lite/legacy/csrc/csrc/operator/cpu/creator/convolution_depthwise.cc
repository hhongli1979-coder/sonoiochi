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

#include "csrc/operator/cpu/creator/convolution_depthwise.h"
#include "csrc/operator/cpu/fp32/convolution_depthwise_fp32.h"
#include "csrc/operator/cpu/uint8/convolution_depthwise_uint8.h"
#if defined(MS_USE_FP16) || defined(FP16_DEBUG)
#include "csrc/operator/cpu/fp16/convolution_depthwise_float16.h"
#endif

namespace mindspore {
namespace predict_c {
OpConvDw::OpConvDw(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {
  MS_LOGD("buildin ops: OpConvDw");
}

ConvolutionDepthwise3x3 *CreateConvDw3x3(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                         const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvolutionDepthwise3x3> op(new ConvolutionDepthwise3x3(inputs, outputs, opDef, ctx, desc));

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("ConvDw 3x3 init Infer Shape failed");
    op.reset();
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("ConvDw 3x3 init failed");
    op.reset();
    return nullptr;
  }
  return op.release();
}

ConvolutionDepthwise *CreateConvDwComm(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                       const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvolutionDepthwise> op(new ConvolutionDepthwise(inputs, outputs, opDef, ctx, desc));

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("OpConv2D init Infer Shape failed");
    op.reset();
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("OpConv2D init failed");
    op.reset();
    return nullptr;
  }
  return op.release();
}

#if defined(MS_USE_FP16) || defined(FP16_DEBUG)
ConvDwFp16 *CreateFp16ConvDw(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvDwFp16> op(new ConvDwFp16(inputs, outputs, opDef, ctx, desc));

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("conv dw fp16 Infer Shape failed");
    op.reset();
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("conv dw fp16 init failed");
    op.reset();
    return nullptr;
  }

  return op.release();
}
#endif

ConvolutionDepthwiseUint8 *CreateQuantConvDw(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  std::unique_ptr<ConvolutionDepthwiseUint8> op(new ConvolutionDepthwiseUint8(inputs, outputs, opDef, ctx, desc));

  auto ret = op->InferShape(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("ConvolutionDepthwiseUint8 init Infer Shape failed");
    op.reset();
    return nullptr;
  }

  ret = op->Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGD("ConvolutionDepthwiseUint8 init failed");
    op.reset();
    return nullptr;
  }
  return op.release();
}

OpBase *ConvDepthwiseCreator(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc) {
  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore convdepthwise's filter from int8 to float failed!");
      return nullptr;
    }
  }

  if (opDef.quantType() == QuantType_AwareTraining) {
    MS_LOGD("create quant-conv-dw op.");
    auto op = CreateQuantConvDw(inputs, outputs, opDef, ctx, desc);
    return op;
  }

#ifdef MS_USE_FP16
  if (ctx->supportFP16 == true) {
    MS_LOGD("create conv dw fp16 op");
    auto op = CreateFp16ConvDw(inputs, outputs, opDef, ctx, desc);
    if (op != nullptr) {
      return op;
    }
  }
#endif

  auto param = opDef.attr_as_DepthwiseConv2D();
  if (param == nullptr) {
    MS_LOGE("get param of DepthwiseConv2D null");
    return nullptr;
  }

  if (param->dilateW() == 1 && param->dilateH() == 1 && param->strideW() == 1 && param->strideH() == 1 &&
      param->kernelW() == 3 && param->kernelH() == 3) {
    auto op = CreateConvDw3x3(inputs, outputs, opDef, ctx, desc);
    return op;
  }
  auto op = CreateConvDwComm(inputs, outputs, opDef, ctx, desc);
  return op;
}

REG_OP(kCPU, OpT_DepthwiseConv2D, ConvDepthwiseCreator)
}  // namespace predict_c
}  // namespace mindspore
