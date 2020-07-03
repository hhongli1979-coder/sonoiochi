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

#include "deconvolution_depthwise.h"

namespace mindspore {
namespace predict_c {
DeConvolutionDepthwise::DeConvolutionDepthwise(const Vector<Tensor *> &inputs,
                                               const Vector<Tensor *> &outputs, const OpDef &opDef,
                                               const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {
  // TODO constructor set name and type
}

DeConvolutionDepthwise::~DeConvolutionDepthwise() {
  if (inWeight != nullptr) {
    delete inWeight;
    inWeight = nullptr;
  }
  if (biasPtr != nullptr) {
    delete[] biasPtr;
    biasPtr = nullptr;
  }
}

int DeConvolutionDepthwise::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = InitParams(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Resize Init failed!")
  }
  return ret;
}

void DeConvolutionDepthwise::DoCompute(float *srcPtr, float *weightPtr, float *dsrPtr, int64_t startW, int64_t startH,
                                       int64_t endW, int64_t endH) {
  for (int64_t hStep = startH; hStep < endH; hStep++) {
    auto hStart = hStep * strideH - padH;
    auto hOff1 = std::max(static_cast<int64_t>(0), (UP_DIV(-hStart, dilateH)));
    auto hOff2 = std::min(kernelW, UP_DIV(inputHeight - hStart, dilateH));

    auto dstHPtr = dsrPtr + hStep * outputWidth * CAL_STEP;
    auto srcHPtr = srcPtr + hStart * inputWidth * CAL_STEP;

    for (int64_t wStep = startW; wStep < endW; wStep++) {
      auto wStart = wStep * strideW - padW;
      auto wOff1 = std::max(static_cast<int64_t>(0), (UP_DIV(-wStart, dilateW)));
      auto wOff2 = std::min(kernelH, UP_DIV(inputWidth - wStart, dilateW));

      auto calDPtr = dstHPtr + wStep * CAL_STEP;
      auto calSPtr = srcHPtr + (wStart + wOff1 * dilateW + hOff1 * dilateH * inputWidth) * CAL_STEP;
      auto calWPtr = weightPtr + (kernelH * hOff1 + wOff1) * CAL_STEP;

      MSDeconvRunForUnitDepthWise(calDPtr, calSPtr, calWPtr, static_cast<size_t>(wOff2 - wOff1),
                                  static_cast<size_t>(hOff2 - hOff1), static_cast<size_t>(kernelH) * CAL_STEP,
                                  static_cast<size_t>(dilateW) * CAL_STEP,
                                  static_cast<size_t>(dilateH * inputWidth * CAL_STEP));
    }
  }
}

void DeConvolutionDepthwise::Compute(float *dstOrigin, float *srcOrigin) {
  for (int cStep = 0; cStep < outputC4; cStep++) {
    auto *dstPtr = dstOrigin + cStep * CAL_STEP * outSize;
    auto *srcPtr = srcOrigin + cStep * CAL_STEP * inSize;
    auto *weightPtr = (float *)inWeight->GetData() + cStep * CAL_STEP * dilateW;

    DoCompute(srcPtr, weightPtr, dstPtr, 0, 0, outputWidth, top);
    DoCompute(srcPtr, weightPtr, dstPtr, 0, botton, outputWidth, outputHeight);
    DoCompute(srcPtr, weightPtr, dstPtr, 0, top, left, botton);
    DoCompute(srcPtr, weightPtr, dstPtr, right, top, outputWidth, botton);

    for (int64_t hStep = top; hStep < botton; hStep++) {
      auto dstHPtr = dstPtr + hStep * outputWidth * 4 + left * 4;
      int64_t hStart = (hStep * strideH - padH) * inputWidth * 4;
      auto srcHPtr = srcPtr + hStart + (left * strideW - padW) * 4;
      MSDeconvRunForLineDepthwise(dstHPtr, srcHPtr, weightPtr, static_cast<size_t>(right - left),
                                  static_cast<size_t>(strideW) * 4, static_cast<size_t>(kernelH),
                                  static_cast<size_t>(kernelW), static_cast<size_t>(dilateW) * 4,
                                  static_cast<size_t>(dilateH * inputWidth) * 4);
    }
  }

  postFunction(srcOrigin, biasPtr, static_cast<size_t>(inSize), static_cast<size_t>(outputC4));
}

int DeConvolutionDepthwise::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);

  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    auto srcOrigin = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    auto dstOrigin = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    (void)memset(srcOrigin, 0, input->GetDataSize() / input->Batch());
    Compute(dstOrigin, srcOrigin);
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}

void DeConvolutionDepthwise::PreInit(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     Vector<Tensor *> &newIn, Vector<Tensor *> &newOut) {
  newIn.resize(3);
  newIn[0] = outputs[0];
  newIn[1] = inputs[1];

  newOut.push_back(inputs[0]);
}

int DeConvolutionDepthwise::InitParams(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  Vector<Tensor *> newIn;
  Vector<Tensor *> newOut;

  PreInit(inputs, outputs, newIn, newOut);
  ConvBase::Init(newIn, newOut);

  outSize = outputHeight * outputWidth;
  inSize = inputHeight * inputWidth;
  kSize = kernelH * kernelW;
  left = DOWN_DIV(padW, strideW);
  top = DOWN_DIV(padH, strideH);
  right = std::max(left + 1, UP_DIV((inputWidth - kernelH * dilateW + padW), strideW));
  botton = std::max(top + 1, UP_DIV((inputHeight - kernelW * dilateH + padH), strideH));

  return RET_OK;
}

int DeConvolutionDepthwise::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = InitParams(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("deConvDe Init failed!")
    return ret;
  }

  Vector<int64_t> dims = {outputC4 * CAL_STEP * kSize};
  inWeight = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr);
  inWeight->MallocData();
  (void)memset(inWeight->GetData(), 0, inWeight->GetDataSize());

  auto bias = MallocBias(inputs, {UP_DIV(outputChannel, 4), 4});
  biasPtr = static_cast<float *>(bias->GetData());
  bias->SetData(nullptr);
  delete bias;

  auto dstWeightPtr = (float *)inWeight->GetData();
  auto srcWeightPtr = (float *)weight->GetData();

  for (int curV = 0, cStep = 0; cStep < outputChannel; cStep++) {
    int divC = cStep / CAL_STEP;
    int ModC = cStep % CAL_STEP;
    for (int hStep = 0; hStep < kernelH; hStep++) {
      for (int wStep = 0; wStep < kernelW; wStep++) {
        auto offset = (wStep + hStep * kernelW + kSize * divC) * CAL_STEP + ModC;
        auto dst = dstWeightPtr + offset;
        *dst = srcWeightPtr[curV++];
      }
    }
  }

  GetWeight(inputs)->ResetData();
  return RET_OK;
}

OpBase *DeDwConvCreator(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                        const InnerContext *ctx, const OpDesc &desc) {
  // TODO check if Quantization
  // TODO Do not support Quant
  if (opDef.quantType() == QuantType_WeightQuant) {
    if (RestoreFilter(opDef, inputs[1]) != RET_OK) {
      MS_LOGE("restore deconvdepwise's filter from int8 to float failed!");
      return nullptr;
    }
  }
  auto *op = new DeConvolutionDepthwise(inputs, outputs, opDef, ctx, desc);
  auto ret = op->InferShape(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGD("DeConvDw infer shape failed");
    return nullptr;
  }
  ret = op->Init(inputs, outputs);
  if (RET_OK != ret) {
    MS_LOGD("DeConvDw Init failed");
    return nullptr;
  }
  return op;
}

REG_OP(kCPU, OpT_DeDepthwiseConv2D, DeDwConvCreator)
}  // namespace predict_c
}  // namespace mindspore
