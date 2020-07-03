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

#include "ms_collection.h"
#include "convolution_depthwise_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"
#include "csrc/runtime/runtime_api.h"

#define UNIT 4
extern "C" {
void MSConvRunForUnitDepthWiseUint8(uint8_t* dst, const int16_t* src, const int16_t* weight, size_t fw, size_t fh,
                                    const ConvolutionDepthwiseUint8::QuantConvolutionParameter* parameter,
                                    const int32_t* biasData);
void MSConvRunForLineDepthWiseUint8(uint8_t* dst, const int16_t* src, const int16_t* weight, size_t width,
                                    ConvolutionDepthwiseUint8::QuantConvolutionParameter* parameters,
                                    const int32_t* biasData);
}

#ifndef MS_USE_NEON
void MSConvRunForUnitDepthWiseUint8(uint8_t* dst, const int16_t* src, const int16_t* weight, size_t fw, size_t fh,
                                    const ConvolutionDepthwiseUint8::QuantConvolutionParameter* parameter,
                                    const int32_t* biasData) {
  int fx, fy;
  int dstTemp[UNIT];
  for (int i = 0; i < UNIT; ++i) {
    dstTemp[i] = 0;
  }
  auto dilateYStep = parameter->dilateYStep / sizeof(int16_t);
  auto dilateXStep = parameter->dilateXStep / sizeof(int16_t);
  auto weightYStep = parameter->weightYStep / sizeof(int16_t);
  const int16_t* srcZ = src;
  const int16_t* weightZ = weight;
  for (fy = 0; fy < fh; ++fy) {
    const int16_t* srcY = srcZ + fy * dilateYStep;
    const int16_t* weightY = weightZ + fy * weightYStep;
    for (fx = 0; fx < fw; ++fx) {
      const int16_t* weightX = weightY + UNIT * fx;
      const int16_t* srcX = srcY + fx * dilateXStep;
      for (int j = 0; j < UNIT; ++j) {
        dstTemp[j] += ((int32_t)srcX[j]) * ((int32_t)weightX[j]);
      }
    }
  }
  for (int i = 0; i < UNIT; i++) {
    int acc = dstTemp[i] + biasData[i];
    acc = SaturatingRoundingDoublingHighMul(acc * (1 << parameter->outputShiftBefore), parameter->outputMultiplier);
    acc = RoundingDivideByPOT(acc, -parameter->outputShiftAfter);
    acc += parameter->outputOffset;
    acc = std::max(acc, parameter->outputActivationMin);
    acc = std::min(acc, parameter->outputActivationMax);
    dst[i] = static_cast<uint8_t>(acc);
  }
}

void MSConvRunForLineDepthWiseUint8(uint8_t* dst, const int16_t* src, const int16_t* weight, size_t width,
                                    ConvolutionDepthwiseUint8::QuantConvolutionParameter* parameters,
                                    const int32_t* biasData) {
  int dx;
  for (dx = 0; dx < width; ++dx) {
    uint8_t* dstX = dst + dx * UNIT;
    auto srcX = src + dx * parameters->strideXStep / sizeof(int16_t);
    MSConvRunForUnitDepthWiseUint8(dstX, srcX, weight, parameters->kw, parameters->kh, parameters, biasData);
  }
}
#endif

namespace mindspore {
namespace predict_c {
ConvolutionDepthwiseUint8::ConvolutionDepthwiseUint8(const Vector<Tensor*>& inputs,
                                                     const Vector<Tensor*>& outputs, const OpDef& opDef,
                                                     const InnerContext* ctx, const OpDesc& desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {}

ConvolutionDepthwiseUint8::~ConvolutionDepthwiseUint8() {
  delete quantParameter;
  delete tempBuffer;
  delete[] mBias;
  delete[] tWeight;
}

STATUS ConvolutionDepthwiseUint8::SetQuantParam(const Vector<Tensor*>& inputs,
                                                const Vector<Tensor*>& outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() >= 2);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == inputs.size() + outputs.size());
  MS_ASSERT(quantArgs.at(0) != nullptr);
  inputScale = quantArgs.at(0)->scale;
  inputZeroPoint = quantArgs.at(0)->zeroPoint;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  filterScale = quantArgs.at(1)->scale;
  filterZeroPoint = quantArgs.at(1)->zeroPoint;
  MS_ASSERT(quantArgs.back() != nullptr);
  outputScale = quantArgs.back()->scale;
  outputZeroPoint = quantArgs.back()->zeroPoint;

  quantParameter = new (std::nothrow) QuantConvolutionParameter;
  if (quantParameter == nullptr) {
    MS_LOGE("new QuantConvolutionParameter failed");
    return RET_ERROR;
  }
  quantParameter->dilateXStep = dilateW * UNIT * sizeof(int16_t);
  quantParameter->dilateYStep = dilateH * inputWidth * UNIT * sizeof(int16_t);
  quantParameter->strideXStep = strideW * UNIT * sizeof(int16_t);
  quantParameter->kh = kernelH;
  quantParameter->kw = kernelW;
  quantParameter->weightYStep = sizeof(int16_t) * kernelW * UNIT;

  const double inputProductScale = inputScale * filterScale;
  double realMultiplier = inputProductScale / outputScale;

  int exponent;
  QuantizeMultiplier(realMultiplier, &quantParameter->outputMultiplier, &exponent);
  if (exponent < 0) {
    quantParameter->outputShiftBefore = 0;
    quantParameter->outputShiftAfter = exponent;
  } else {
    quantParameter->outputShiftBefore = exponent;
    quantParameter->outputShiftAfter = 0;
  }
  CalculateActivationRangeUint8(activationType, outputZeroPoint, outputScale, &quantParameter->outputActivationMin,
                                &quantParameter->outputActivationMax);
  quantParameter->outputOffset = outputZeroPoint;
  return RET_OK;
}

void ConvolutionDepthwiseUint8::GetBorder() {
  // Compute Mid Rect
  l = 0;
  t = 0;
  r = outputWidth;
  b = outputHeight;
  for (; l * strideW - padW < 0; l++) {
    // do nothing
  }
  for (; t * strideH - padH < 0; t++) {
    // do nothing
  }
  for (; (r - 1) * strideW - padW + kernelW * dilateW > inputWidth && r > l; r--) {
    // do nothing
  }
  for (; (b - 1) * strideH - padH + kernelH * dilateH > inputHeight && b > t; b--) {
    // do nothing
  }
}

void ConvolutionDepthwiseUint8::ComputeBorder(uint8_t* dstZ, const int16_t* srcZ, const int16_t* weightDZ, int L, int T,
                                              int R, int B, const int32_t* biasData) {
  for (int dy = T; dy < B; ++dy) {
    uint8_t* dstY = dstZ + dy * dstYStep;
    int srcStartY = dy * strideH - padH;
    int sfy = MSMAX(0, (UP_DIV(-srcStartY, dilateH)));
    int efy = MSMIN(kernelH, UP_DIV(inputHeight - srcStartY, dilateH));
    auto srcDY = srcZ + (srcStartY + sfy * dilateH) * srcYStep;
    auto weightDY = weightDZ + sfy * kernelW * UNIT;
    for (int dx = L; dx < R; ++dx) {
      uint8_t* dstX = dstY + UNIT * dx;
      int srcStartX = dx * strideW - padW;
      auto srcDX = srcDY + srcStartX * UNIT;
      int sfx = MSMAX(0, (UP_DIV(-srcStartX, dilateW)));
      int efx = MSMIN(kernelW, UP_DIV(inputWidth - srcStartX, dilateW));

      MSConvRunForUnitDepthWiseUint8(dstX, srcDX + (sfx * dilateW) * UNIT, weightDY + UNIT * sfx, efx - sfx, efy - sfy,
                                     quantParameter, biasData);
    }
  }
}

int ConvolutionDepthwiseUint8::Init(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  ConvBase::Init(inputs, outputs);

  // get quant-param
  auto status = SetQuantParam(inputs, outputs);
  if (status != RET_OK) {
    MS_LOGE("SetQuantParam failed: %d", status);
    return status;
  }

  // compute border
  GetBorder();

  dstYStep = outputWidth * UNIT;
  srcYStep = inputWidth * UNIT;
  weightZStep = kernelH * kernelW * UNIT;

  // set weight
  int64_t depthQuad = UP_DIV(outputChannel, UNIT);
  int64_t planeStride = kernelW * kernelH * UNIT;
  const uint8_t* tempWeight = (uint8_t*)weight->GetData();
  int64_t kernelSize = depthQuad * planeStride;
  tWeight = reinterpret_cast<int16_t*>(malloc(sizeof(int16_t) * kernelSize));
  (void)memset(tWeight, 0, sizeof(int16_t) * kernelSize);
  for (int c = 0; c < outputChannel; c++) {
    int plane = c / UNIT;
    int offset = c % UNIT;
    for (int i = 0; i < kernelW * kernelH; i++) {
      int16_t* dst = tWeight + plane * planeStride + offset + i * UNIT;
      *dst = (int16_t)((int32_t)tempWeight[i * outputChannel + c] - filterZeroPoint);
    }
  }

  // set bias
  int64_t vec[] = {MSGN_UP4(outputChannel)};
  auto biasTensor = MallocBias(inputs, Vector<int64_t>(vec, 1));
  if (biasTensor == nullptr) {
    MS_LOGE("Malloc bias failed.")
    return RET_ERROR;
  }

  auto originBiasData = (int32_t*)biasTensor->GetData();
  mBias = reinterpret_cast<int32_t*>(malloc(sizeof(int32_t) * biasTensor->GetElementSize()));
  (void)memset(mBias, 0,
                  biasTensor->GetElementSize() * sizeof(int32_t));
  (void)memcpy(mBias, originBiasData,
                  biasTensor->GetElementSize() * sizeof(int32_t));
  delete biasTensor;

  // set tempBuffer
  int threadNumber = MAX(threadCount, 1);
  int64_t tmpV[] = {threadNumber, inputHeight, inputWidth, UNIT};
  tempBuffer = new Tensor(DataType_DT_INT16, Vector<int64_t>(tmpV, 5), Format_NCHW, nullptr);
  tempBuffer->MallocData();
  (void)memset(tempBuffer->GetData(), 0, tempBuffer->GetDataSize());
  tempBuffer->SetStride();

  return RET_OK;
}

int ConvolutionDepthwiseUint8::DoExecute(int tId) {
  auto colBuffer = (int16_t*)tempBuffer->GetData() + tempBuffer->Stride(0) * tId;
  for (int z = tId; z < inputC4; z += threadNumber) {
    auto srcZ = srcOrigin + z * inputWidth * inputHeight * UNIT;
    MSUInt8ToInt16WithOffsetC4Fast(colBuffer, srcZ, inputZeroPoint, inputHeight * inputWidth, 1, 0, 0);
    const int32_t* curBiasPtr = mBias + z * UNIT;
    uint8_t* dstZ = dstOrigin + z * outputWidth * outputHeight * UNIT;

    const int16_t* weightDZ = tWeight + z * weightZStep;

    ComputeBorder(dstZ, colBuffer, weightDZ, 0, 0, outputWidth, t, curBiasPtr);
    ComputeBorder(dstZ, colBuffer, weightDZ, 0, b, outputWidth, outputHeight, curBiasPtr);
    ComputeBorder(dstZ, colBuffer, weightDZ, 0, t, l, b, curBiasPtr);
    ComputeBorder(dstZ, colBuffer, weightDZ, r, t, outputWidth, b, curBiasPtr);

    if (r > l) {
      for (int dy = t; dy < b; ++dy) {
        uint8_t* dstY = dstZ + dy * dstYStep;
        int srcStartY = dy * strideH - padH;
        const int16_t* srcDY = colBuffer + srcStartY * srcYStep;

        MSConvRunForLineDepthWiseUint8(dstY + l * UNIT, srcDY + (l * strideW - padW) * UNIT, weightDZ, r - l,
                                       quantParameter, curBiasPtr);
      }
    }
  }
  return RET_OK;
}

int DwConvUint8Run(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  auto deConv = (ConvolutionDepthwiseUint8*)cdata;
  deConv->DoExecute(task_id);
  return RET_OK;
}

int ConvolutionDepthwiseUint8::Execute(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  auto ret = PreExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PreExecute failed");
    return ret;
  }

  Tensor* input = inputs[0];
  input->SetStride();
  Tensor* output = outputs[0];
  output->SetStride();

  const int64_t outputBatch = output->Batch();
  threadNumber = std::max(threadCount, 1);
  threadNumber = std::min(threadNumber, (int)inputC4);

  for (int batchIndex = 0; batchIndex < outputBatch; ++batchIndex) {
    srcOrigin = (uint8_t*)input->GetData() + batchIndex * input->Stride(0);
    dstOrigin = (uint8_t*)output->GetData() + batchIndex * output->Stride(0);

    auto ret = LiteBackendParallelLaunch(DwConvUint8Run, this, threadNumber);
    if (ret != RET_OK) {
      return ret;
    }
  }

  ret = PostExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PostExecute failed");
    return ret;
  }
  return RET_OK;
}

int ConvolutionDepthwiseUint8::ReSize(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  ConvBase::Init(inputs, outputs);
  // compute border
  GetBorder();

  dstYStep = outputWidth * UNIT;
  srcYStep = inputWidth * UNIT;

  // set tempBuffer
  int threadNumber = std::max(threadCount, 1);
  if (tempBuffer != nullptr) {
    delete (tempBuffer);
  }
  int64_t vec[] = {threadNumber, inputHeight, inputWidth, UNIT};
  tempBuffer = new Tensor(DataType_DT_INT16, Vector<int64_t>(vec, 4), Format_NCHW, nullptr);
  tempBuffer->MallocData();
  (void)memset(tempBuffer->GetData(), 0, tempBuffer->GetDataSize());
  tempBuffer->SetStride();

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
