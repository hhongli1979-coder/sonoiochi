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

#include "csrc/operator/cpu/common/convolution_base.h"

namespace mindspore {
namespace predict_c {
void ConvBase::SetConv2DParam(const OpDef &opDef) {
  conv2Dparams = opDef.attr_as_Conv2D();
  activationType = conv2Dparams->activationType();
  padMode = conv2Dparams->padMode();
  padW = conv2Dparams->padLeft();
  padH = conv2Dparams->padUp();
  kernelH = conv2Dparams->kernelH();
  kernelW = conv2Dparams->kernelW();
  strideW = conv2Dparams->strideW();
  strideH = conv2Dparams->strideH();
  dilateW = conv2Dparams->dilateW();
  dilateH = conv2Dparams->dilateH();
  outputChannel = conv2Dparams->channelOut();
  inputChannel = conv2Dparams->channelIn();
}

void ConvBase::SetDepthwiseConv2DParam(const OpDef &opDef) {
  depthwiseConv2D = opDef.attr_as_DepthwiseConv2D();
  activationType = depthwiseConv2D->activationType();
  padMode = depthwiseConv2D->padMode();
  kernelH = depthwiseConv2D->kernelH();
  kernelW = depthwiseConv2D->kernelW();
  padW = depthwiseConv2D->padLeft();
  padH = depthwiseConv2D->padUp();
  strideW = depthwiseConv2D->strideW();
  strideH = depthwiseConv2D->strideH();
  dilateW = depthwiseConv2D->dilateW();
  dilateH = depthwiseConv2D->dilateH();
}

void ConvBase::SetDeDepthwiseConv2DParam(const OpDef &opDef) {
  deDwConv2Dparams = opDef.attr_as_DeDepthwiseConv2D();
  padMode = deDwConv2Dparams->padMode();
  padW = deDwConv2Dparams->padLeft();
  padH = deDwConv2Dparams->padUp();
  kernelW = deDwConv2Dparams->kernelW();
  kernelH = deDwConv2Dparams->kernelH();
  strideH = deDwConv2Dparams->strideH();
  strideW = deDwConv2Dparams->strideW();
  dilateW = deDwConv2Dparams->dilateW();
  dilateH = deDwConv2Dparams->dilateH();
}

void ConvBase::SetDeConv2DParam(const OpDef &opDef) {
  deConv2Dparams = opDef.attr_as_DeConv2D();
  padMode = deConv2Dparams->padMode();
  padW = deConv2Dparams->padLeft();
  padH = deConv2Dparams->padUp();
  kernelW = deConv2Dparams->kernelW();
  kernelH = deConv2Dparams->kernelH();
  strideH = deConv2Dparams->strideH();
  strideW = deConv2Dparams->strideW();
  dilateW = deConv2Dparams->dilateW();
  dilateH = deConv2Dparams->dilateH();
  outputChannel = deConv2Dparams->channelOut();
  inputChannel = deConv2Dparams->channelIn();
}

ConvBase::ConvBase(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                   const InnerContext *ctx, const OpDesc &desc)
    : OpBase(inputs, outputs, &opDef, ctx) {
  // TODO set numThread
  inputs[0]->SetFormat(Format_NC4HW4);
  threadCount = ctx->threadNum;
  quantType = opDef.quantType();
  if (GetOpTypeName(opDef) == "Conv2D") {
    SetConv2DParam(opDef);
  } else if (GetOpTypeName(opDef) == "DepthwiseConv2D") {
    SetDepthwiseConv2DParam(opDef);
  } else if (GetOpTypeName(opDef) == "DeDepthwiseConv2D") {
    SetDeDepthwiseConv2DParam(opDef);
  } else if (GetOpTypeName(opDef) == "DeConv2D") {
    SetDeConv2DParam(opDef);
  } else {
    // TODO return error, invalid op type
  }
  orgpadW = padW;
  orgpadH = padH;
  postFunction = getPostFunction();
  name = String(opDef.name()->c_str());
  ctx_ = ctx;
}

int ConvBase::InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (inputs.size() > kConv2dInputNum) {
    return RET_ERROR;
  }
  inputs.front()->SetFormat(Format_NC4HW4);
  auto input = inputs[0];
  int64_t inputWidth = input->Width();
  int64_t inputHeight = input->Height();
  int64_t outputWidth = 0;
  int64_t outputHeight = 0;

  /* conv2D, convdepthwise */
  if (conv2Dparams != nullptr || depthwiseConv2D != nullptr) {
    if (padMode == PadMode_SAME) {
      outputWidth = static_cast<int64_t>(ceil(static_cast<float>(inputWidth) / static_cast<float>(strideW)));
      outputHeight = static_cast<int64_t>(ceil(static_cast<float>(inputHeight) / static_cast<float>(strideH)));
      padW = ((outputWidth - 1) * strideW + (kernelW - 1) * dilateW + 1 - inputWidth) / 2;
      padH = ((outputHeight - 1) * strideH + (kernelH - 1) * dilateH + 1 - inputHeight) / 2;
    } else {
      outputWidth = static_cast<int64_t>(
        ceil((static_cast<float>(inputWidth) + static_cast<float>(padW) + static_cast<float>(padW) -
              (static_cast<float>(kernelW) - 1) * static_cast<float>(dilateW)) /
             static_cast<float>(strideW)));
      outputHeight = static_cast<int64_t>(
        ceil((static_cast<float>(inputHeight) + static_cast<float>(padH) + static_cast<float>(padH) -
              (static_cast<float>(kernelH) - 1) * static_cast<float>(dilateH)) /
             static_cast<float>(strideH)));
    }
  } else {
    /* deconv2D, deconvdepthwise */
    outputWidth = strideW * (inputWidth - 1) + kernelW - padW - padW;
    outputHeight = strideH * (inputHeight - 1) + kernelH - padH - padH;

    if ((outputWidth + 2 * padW - kernelW) % strideW != 0) {
      outputHeight += (outputWidth + 2 * padW - kernelW) % strideW;
    }

    if ((outputHeight + 2 * padH - kernelH) % strideH != 0) {
      outputHeight += (outputHeight + 2 * padH - kernelH) % strideH;
    }
  }

  outputs.front()->SetFormat(input->GetFormat());
  MS_ASSERT(inputs.size() > 1);
  MS_ASSERT(inputs.at(1) != nullptr);
  if (conv2Dparams != nullptr) {
    int64_t vec[] = {input->Batch(), inputs.at(1)->Batch(), outputHeight, outputWidth};
    outputs.front()->SetDims(Vector<int64_t >(vec, sizeof(vec)/sizeof(vec[0])));
  } else if (deConv2Dparams != nullptr) {
    int64_t vec[] = {input->Batch(), inputs.at(1)->Channel(), outputHeight, outputWidth};
    outputs.front()->SetDims(Vector<int64_t >(vec, sizeof(vec)/sizeof(vec[0])));
  } else {
    // todo(00500767) check if dedepthwise co = ci * mul
    auto channelIn = inputs.at(1)->Channel();
    auto multi = inputs.at(1)->Batch();
    auto channelOut = channelIn * multi;
    int64_t vec[] = {input->Batch(), channelOut, outputHeight, outputWidth};
    outputs.front()->SetDims(Vector<int64_t >(vec, sizeof(vec)/sizeof(vec[0])));
  }

  outputs.front()->SetDataType(input->GetDataType());
  return RET_OK;
}

void ConvBase::reorderWeight(float *dest, const float *source, int64_t depth, int64_t outputCount, int64_t kernelSize,
                             float *cache) {
  auto alignDepth = MSGN_UP4(depth);
  for (int b = 0; b < outputCount; ++b) {
    auto dst = cache + b * alignDepth * kernelSize;
    auto src = source + b * depth * kernelSize;
    MSPackC4(dst, src, static_cast<size_t>(kernelSize), static_cast<size_t>(depth));
  }
  MSPackC4(dest, cache, static_cast<size_t>(kernelSize * MSGN_UP4(depth)), static_cast<size_t>(outputCount));
}

int ConvBase::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  input = inputs[0];
  inputBatch = input->Batch();
  inputWidth = input->Width();
  inputHeight = input->Height();
  inputChannel = input->Channel();
  inputC4 = UP_DIV(inputChannel, 4);

  output = outputs[0];
  outputBatch = output->Batch();
  outputWidth = output->Width();
  outputHeight = output->Height();
  outputChannel = output->Channel();
  outputC4 = UP_DIV(outputChannel, 4);

  weight = inputs[1];

  if (padMode == PadMode_SAME) {
    padW = ((outputWidth - 1) * strideW + (kernelW - 1) * dilateW + 1 - inputWidth) / 2;
    padH = ((outputHeight - 1) * strideH + (kernelH - 1) * dilateH + 1 - inputHeight) / 2;
  }
  return RET_OK;
}

ConvBase::POSTFUNCTION ConvBase::getPostFunction() const {
  if (activationType == ActivationType_RELU) {
    return MSAddBiasRelu;
  }
  if (activationType == ActivationType_RELU6) {
    return MSAddBiasRelu6;
  }
  return MSAddBias;
}
}  // namespace predict_c
}  // namespace mindspore
