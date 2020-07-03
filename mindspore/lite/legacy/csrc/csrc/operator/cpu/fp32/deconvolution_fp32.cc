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

#include "deconvolution_fp32.h"

namespace mindspore {
namespace predict_c {
DeconvolutionFp32::DeconvolutionFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : ConvBase(inputs, outputs, opDef, ctx, desc) {}

DeconvolutionFp32::~DeconvolutionFp32() {
  if (inWeight != nullptr) {
    delete inWeight;
    inWeight = nullptr;
  }

  if (bias != nullptr) {
    delete bias;
    bias = nullptr;
  }

  if (tempColTotalBuffer != nullptr) {
    delete tempColTotalBuffer;
    tempColTotalBuffer = nullptr;
  }

  if (cache != nullptr) {
    delete cache;
    cache = nullptr;
  }
}

int DeconvolutionFp32::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (tempColTotalBuffer != nullptr) {
    delete tempColTotalBuffer;
    tempColTotalBuffer = nullptr;
  }
  ConvBase::Init(inputs, outputs);

  auto kernelCount = outputChannel * kernelH * kernelW;
  tempColTotalBuffer = new Tensor(DataType_DT_FLOAT, {kernelCount, inputHeight * inputWidth, 4}, Format_NCHW, nullptr);
  tempColTotalBuffer->MallocData();

  return RET_OK;
}

int DeconvolutionFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ConvBase::Init(inputs, outputs);

  bias = MallocBias(inputs, {UP_DIV(outputChannel, 4), 4});

  auto weightDataSize = weight->GetElementSize();
  auto weightCalSize = (int)weightDataSize / outputChannel;
  Vector<int64_t> dims = {outputC4, UP_DIV(weightCalSize, 4), 16};

  inWeight = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr);
  auto ret = inWeight->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("malloc inWeight failed");
    return RET_ERROR;
  }
  float *dest = (float *)inWeight->GetData();

  int alignedWeightSize = MSGN_UP4(outputChannel) * MSGN_UP4(inputChannel) * kernelW * kernelH;
  cache = new Tensor(DataType_DT_FLOAT, {alignedWeightSize}, Format_NCHW, nullptr);
  cache->MallocData();
  float *cacheAddress = (float *)cache->GetData();

  // _transformWeight
  // c, n, h, w -> c/4, n, h, w, 4

  MSPackC4(dest, (float *)weight->GetData(), kernelH * kernelW * outputChannel, inputChannel);
  // Permute: c/4, n, h, w, 4 -> n, h, w, c/4, 4
  auto outside = kernelW * kernelH * outputChannel;
  for (int oc = 0; oc < outside; ++oc) {
    auto srcOc = dest + oc * 4;
    auto dstOc = cacheAddress + oc * 4 * inputC4;
    for (int ic = 0; ic < inputC4; ++ic) {
      auto srcIc = srcOc + ic * 4 * outside;
      auto dstIc = dstOc + ic * 4;
      Float4::SetValue(dstIc, Float4::GetValue(srcIc));
    }
  }
  // n, h, w, c/4, 4 -> n/4, c/4, h, w, 4, 4
  MSPackC4(dest, cacheAddress, inputC4 * kernelH * kernelW * 4, outputChannel);

  auto kernelCount = outputChannel * kernelH * kernelW;
  tempColTotalBuffer = new Tensor(DataType_DT_FLOAT, {kernelCount, inputHeight * inputWidth, 4}, Format_NCHW, nullptr);
  tempColTotalBuffer->MallocData();
  GetWeight(inputs)->ResetData();
  return RET_OK;
}

void DeconvolutionFp32::DoExecute(int tId, float *inputPtr, float *weightAddr, float *colBufferPtr) {
  auto kernelCount = outputC4 * kernelH * kernelW;
  auto kcUnit = UP_DIV(kernelCount, threadCount);

  auto zStart = tId * kcUnit;
  auto zEnd = std::min(zStart + kcUnit, kernelCount);
  if (zEnd <= zStart) {
    return;
  }
  auto kcSize = zEnd - zStart;

  auto tempColBuffer = std::unique_ptr<mindspore::predict_c::Tensor>(
    new Tensor(DataType_DT_FLOAT, {kcSize, inputHeight * inputWidth, 4}, Format_NCHW, nullptr));
  tempColBuffer->SetData(colBufferPtr + tempColTotalBuffer->Stride(0) * zStart);

  auto tempWeightBuffer = std::unique_ptr<mindspore::predict_c::Tensor>(
    new Tensor(DataType_DT_FLOAT, {kcSize, inputC4, 16}, Format_NCHW, nullptr));
  tempWeightBuffer->SetData(weightAddr + inputC4 * 16 * zStart);

  auto tempInputBuffer = std::unique_ptr<mindspore::predict_c::Tensor>(
    new Tensor(DataType_DT_FLOAT, {inputC4, inputWidth * inputHeight, 4}, Format_NCHW, nullptr));
  tempInputBuffer->SetData(inputPtr);

  Unique_ptr<MatrixMultiply> computor(new MatrixMultiply(maxDepth));

  computor->doMatrixMultiplication(tempInputBuffer.get(), tempWeightBuffer.get(), tempColBuffer.get(), false);

  tempColBuffer->SetData(nullptr);
  tempWeightBuffer->SetData(nullptr);
  tempInputBuffer->SetData(nullptr);
}

void DeconvolutionFp32::DoPostExecute(int tId, float *colBufferPtr, float *outputPtr) {
  auto dstZ = outputPtr + tId * outputHeight * outputWidth * 4;
  auto srcZ = colBufferPtr + kernelH * kernelW * 4 * inputHeight * inputWidth * tId;

  (void)memset(dstZ, 0, 4 * outputHeight * outputWidth * sizeof(float));
  for (int oy = 0; oy < inputHeight; ++oy) {
    for (int ox = 0; ox < inputWidth; ++ox) {
      int srcStartX = ox * strideW - padW;
      int srcStartY = oy * strideH - padH;

      int sfy = MSMAX(0, (UP_DIV(-srcStartY, dilateH)));
      int efy = MSMIN(kernelH, UP_DIV(outputHeight - srcStartY, dilateH));
      int sfx = MSMAX(0, (UP_DIV(-srcStartX, dilateW)));
      int efx = MSMIN(kernelW, UP_DIV(outputWidth - srcStartX, dilateW));

      auto dstStart = dstZ + srcStartX * 4 + srcStartY * outputWidth * 4;
      auto srcStart = srcZ + 4 * (ox + oy * inputWidth);

      for (int fy = sfy; fy < efy; ++fy) {
        auto dstY = dstStart + fy * 4 * dilateH * outputWidth;
        auto srcY = srcStart + fy * kernelW * inputHeight * inputWidth * 4;

        for (int fx = sfx; fx < efx; ++fx) {
          auto dstX = dstY + fx * dilateW * 4;
          auto srcX = srcY + fx * inputHeight * inputWidth * 4;
          Float4::SetValue(dstX, Float4::GetValue(dstX) + Float4::GetValue(srcX));
        }
      }
    }
  }
  postFunction(dstZ, biasPtr + 4 * tId, outputHeight * outputWidth, 1);
}

int DeconvolutionFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);

  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    auto inputPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    auto outputPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto weightAddr = (float *)inWeight->GetData();
    auto colBufferPtr = (float *)tempColTotalBuffer->GetData();
    biasPtr = (float *)bias->GetData();

    for (int taskId = 0; taskId < threadCount; taskId++) {
      DoExecute(taskId, inputPtr, weightAddr, colBufferPtr);
    }

    for (int taskId = 0; taskId < outputC4; taskId += threadCount) {
      DoPostExecute(taskId, colBufferPtr, outputPtr);
    }
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
