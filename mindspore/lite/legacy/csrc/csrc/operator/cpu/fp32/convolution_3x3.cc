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

#include "./convolution_3x3.h"
#include "op_common.h"
#include "csrc/operator/cpu/common/op_float4.h"
#include "csrc/runtime/runtime_api.h"

#define INPUT_SIZE 64
#define WEIGHT_SIZE 256
#define SRC_KRENEL_SIZE 9
#define KRENEL_DIM 4
#define KRENEL_SIZE 16

namespace mindspore {
namespace predict_c {
Convolution3x3::Convolution3x3(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                               const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpConv(inputs, outputs, opDef, ctx, desc), originWeightTensor(GetWeight(inputs)) {
  impl = "Convolution3x3";
}

Convolution3x3::~Convolution3x3() {
  if (inWeight != nullptr) {
    delete inWeight;
    inWeight = nullptr;
  }
  if (inBias != nullptr) {
    delete inBias;
    inBias = nullptr;
  }
  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }
}

int Convolution3x3::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }

  ConvBase::Init(inputs, outputs);
  auto ret = InitInTensor(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv 3x3 resize Init In Tensor failed!")
    return ret;
  }
  return RET_OK;
}

void Convolution3x3::InputUnitTransform(const float *srcPtr, float *dstPtr, size_t inputStep) {
  Float4 temp00, temp01, temp02, temp03;
  Float4 temp10, temp11, temp12, temp13;
  Float4 temp20, temp21, temp22, temp23;
  Float4 temp30, temp31, temp32, temp33;

  temp00 = Float4::GetValue(srcPtr + 4 * 0) - Float4::GetValue(srcPtr + 4 * 8);
  temp01 = Float4::GetValue(srcPtr + 4 * 1) - Float4::GetValue(srcPtr + 4 * 9);
  temp02 = Float4::GetValue(srcPtr + 4 * 2) - Float4::GetValue(srcPtr + 4 * 10);
  temp03 = Float4::GetValue(srcPtr + 4 * 3) - Float4::GetValue(srcPtr + 4 * 11);
  temp10 = Float4::GetValue(srcPtr + 4 * 4) + Float4::GetValue(srcPtr + 4 * 8);
  temp11 = Float4::GetValue(srcPtr + 4 * 5) + Float4::GetValue(srcPtr + 4 * 9);
  temp12 = Float4::GetValue(srcPtr + 4 * 6) + Float4::GetValue(srcPtr + 4 * 10);
  temp13 = Float4::GetValue(srcPtr + 4 * 7) + Float4::GetValue(srcPtr + 4 * 11);
  temp20 = Float4::GetValue(srcPtr + 4 * 8) - Float4::GetValue(srcPtr + 4 * 4);
  temp21 = Float4::GetValue(srcPtr + 4 * 9) - Float4::GetValue(srcPtr + 4 * 5);
  temp22 = Float4::GetValue(srcPtr + 4 * 10) - Float4::GetValue(srcPtr + 4 * 6);
  temp23 = Float4::GetValue(srcPtr + 4 * 11) - Float4::GetValue(srcPtr + 4 * 7);
  temp30 = Float4::GetValue(srcPtr + 4 * 12) - Float4::GetValue(srcPtr + 4 * 4);
  temp31 = Float4::GetValue(srcPtr + 4 * 13) - Float4::GetValue(srcPtr + 4 * 5);
  temp32 = Float4::GetValue(srcPtr + 4 * 14) - Float4::GetValue(srcPtr + 4 * 6);
  temp33 = Float4::GetValue(srcPtr + 4 * 15) - Float4::GetValue(srcPtr + 4 * 7);

  Float4::SetValue(dstPtr + inputStep * 0, temp00 - temp02);
  Float4::SetValue(dstPtr + inputStep * 1, temp01 + temp02);
  Float4::SetValue(dstPtr + inputStep * 2, temp02 - temp01);
  Float4::SetValue(dstPtr + inputStep * 3, temp03 - temp01);
  Float4::SetValue(dstPtr + inputStep * 4, temp10 - temp12);
  Float4::SetValue(dstPtr + inputStep * 5, temp11 + temp12);
  Float4::SetValue(dstPtr + inputStep * 6, temp12 - temp11);
  Float4::SetValue(dstPtr + inputStep * 7, temp13 - temp11);
  Float4::SetValue(dstPtr + inputStep * 8, temp20 - temp22);
  Float4::SetValue(dstPtr + inputStep * 9, temp21 + temp22);
  Float4::SetValue(dstPtr + inputStep * 10, temp22 - temp21);
  Float4::SetValue(dstPtr + inputStep * 11, temp23 - temp21);
  Float4::SetValue(dstPtr + inputStep * 12, temp30 - temp32);
  Float4::SetValue(dstPtr + inputStep * 13, temp31 + temp32);
  Float4::SetValue(dstPtr + inputStep * 14, temp32 - temp31);
  Float4::SetValue(dstPtr + inputStep * 15, temp33 - temp31);
}

void Convolution3x3::OutputUnitTransform(const float *srcPtr, float *dstPtr, size_t outputStep) {
  Float4 temp00;
  Float4 temp01;
  Float4 temp02;
  Float4 temp03;
  Float4 temp10;
  Float4 temp11;
  Float4 temp12;
  Float4 temp13;

  temp00 = Float4::GetValue(srcPtr + outputStep * 0) + Float4::GetValue(srcPtr + outputStep * 4) +
           Float4::GetValue(srcPtr + outputStep * 8);
  temp01 = Float4::GetValue(srcPtr + outputStep * 1) + Float4::GetValue(srcPtr + outputStep * 5) +
           Float4::GetValue(srcPtr + outputStep * 9);
  temp02 = Float4::GetValue(srcPtr + outputStep * 2) + Float4::GetValue(srcPtr + outputStep * 6) +
           Float4::GetValue(srcPtr + outputStep * 10);
  temp03 = Float4::GetValue(srcPtr + outputStep * 3) + Float4::GetValue(srcPtr + outputStep * 7) +
           Float4::GetValue(srcPtr + outputStep * 11);
  temp10 = Float4::GetValue(srcPtr + outputStep * 4) - Float4::GetValue(srcPtr + outputStep * 8) +
           Float4::GetValue(srcPtr + outputStep * 12);
  temp11 = Float4::GetValue(srcPtr + outputStep * 5) - Float4::GetValue(srcPtr + outputStep * 9) +
           Float4::GetValue(srcPtr + outputStep * 13);
  temp12 = Float4::GetValue(srcPtr + outputStep * 6) - Float4::GetValue(srcPtr + outputStep * 10) +
           Float4::GetValue(srcPtr + outputStep * 14);
  temp13 = Float4::GetValue(srcPtr + outputStep * 7) - Float4::GetValue(srcPtr + outputStep * 11) +
           Float4::GetValue(srcPtr + outputStep * 15);

  Float4::SetValue(dstPtr + 4 * 0, temp00 + temp01 + temp02);
  Float4::SetValue(dstPtr + 4 * 1, temp01 - temp02 + temp03);
  Float4::SetValue(dstPtr + 4 * 2, temp10 + temp11 + temp12);
  Float4::SetValue(dstPtr + 4 * 3, temp11 - temp12 + temp13);
}

void Convolution3x3::WeightUnitTransform(const float *srcKernel, float *dstKernel, int offestX, int offestY) const {
  float GW[4][3];
  for (int i = 0; i < 3; i++) {
    GW[0][i] = srcKernel[i];
    GW[1][i] = 0.5f * srcKernel[i] + 0.5f * srcKernel[i + 3] + 0.5f * srcKernel[i + 6];
    GW[2][i] = 0.5f * srcKernel[i] - 0.5f * srcKernel[i + 3] + 0.5f * srcKernel[i + 6];
    GW[3][i] = srcKernel[i + 6];
  }

  float GWGT[KRENEL_SIZE];
  for (int i = 0; i < 4; i++) {
    GWGT[i * 4 + 0] = GW[i][0];
    GWGT[i * 4 + 1] = 0.5f * GW[i][0] + 0.5f * GW[i][1] + 0.5f * GW[i][2];
    GWGT[i * 4 + 2] = 0.5f * GW[i][0] - 0.5f * GW[i][1] + 0.5f * GW[i][2];
    GWGT[i * 4 + 3] = GW[i][2];
  }

  for (int i = 0; i < KRENEL_SIZE; i++) {
    auto outputChannel = dstKernel + i * inputC4 * outputC4 * KRENEL_SIZE;
    outputChannel[4 * offestY + offestX] = GWGT[i];
  }
}

void Convolution3x3::InputTransform(int xIndex, int computeUnit, const float *srcInput, float *dstInput,
                                    float *blockPtr) {
  int64_t inputStep = 4 * computeUnit * inputC4;
  int64_t inC4Block = inputWidth * inputHeight * 4;

  for (int xi = 0; xi < computeUnit; xi++) {
    auto index = xIndex + xi;
    int64_t srcX = (index % wUnit) * 2 - padW;
    int64_t srcY = (index / wUnit) * 2 - padH;

    int64_t startX = MSMAX(0, srcX) - srcX;
    int64_t endX = MSMIN(srcX + 4, inputWidth) - srcX;
    int64_t startY = MSMAX(0, srcY) - srcY;
    int64_t endY = MSMIN(srcY + 4, inputHeight) - srcY;

    (void)memset(blockPtr, 0, INPUT_SIZE * sizeof(float));

    int dstBaseOffest = 4 * xi;
    int64_t srcBaseOffest = 4 * (srcX + srcY * inputWidth);
    for (int inIndex = 0; inIndex < inputC4; inIndex++) {
      int dstOffest = dstBaseOffest + inIndex * 4 * computeUnit;
      float *dstStart = dstInput + dstOffest;

      int64_t srcOffest = srcBaseOffest + inIndex * inC4Block;
      const float *srcStart = srcInput + srcOffest;

      if (endX > startX) {
        for (int64_t indexY = startY; indexY < endY; indexY++) {
          if (endY < startY) {
            return;
          }
          auto dst = blockPtr + indexY * KRENEL_SIZE + 4 * startX;
          auto src = srcStart + 4 * inputWidth * indexY + 4 * startX;
          (void)memcpy(dst, src, 4 * (endX - startX) * sizeof(float));
        }
      }
      InputUnitTransform(blockPtr, dstStart, static_cast<size_t>(inputStep));
    }
  }
}

void Convolution3x3::OutputTransform(int xIndex, int computeUnit, const float *srcOutput, float *dstOutput,
                                     float *blockPtr) {
  int64_t outputStep = outputC4 * 4 * computeUnit;
  int64_t outC4Block = outputWidth * outputHeight * 4;
  for (int xi = 0; xi < computeUnit; xi++) {
    int64_t wIndex = (xIndex + xi) % wUnit;
    int64_t hIndex = (xIndex + xi) / wUnit;

    int srcBaseOffest = 4 * xi;
    int64_t dstBaseOffest = 4 * (wIndex * 2 + hIndex * 2 * outputWidth);
    for (int outIndex = 0; outIndex < outputC4; outIndex++) {
      int srcOffest = srcBaseOffest + outIndex * computeUnit * 4;
      auto src = srcOutput + srcOffest;
      int64_t dstOffest = dstBaseOffest + outIndex * outC4Block;
      auto dst = dstOutput + dstOffest;

      OutputUnitTransform(src, blockPtr, static_cast<size_t>(outputStep));

      Float4::SetValue(dst, Float4::GetValue(blockPtr));
      bool saveWidth = wIndex * 2 + 1 < outputWidth;
      bool saveHeight = hIndex * 2 + 1 < outputHeight;
      if (saveWidth) {
        Float4::SetValue(dst + 4, Float4::GetValue(blockPtr + 4));
      }
      if (saveHeight) {
        Float4::SetValue(dst + outputWidth * 4, Float4::GetValue(blockPtr + 8));
        if (saveWidth) {
          Float4::SetValue(dst + outputWidth * 4 + 4, Float4::GetValue(blockPtr + 12));
        }
      }
    }
  }
}

void Convolution3x3::WeightTransform(float *reorderedWeight, const float *weightPtr) {
  for (int outIndex = 0; outIndex < outputChannel; outIndex++) {
    for (int inIndex = 0; inIndex < inputChannel; inIndex++) {
      const int64_t srcOffest = SRC_KRENEL_SIZE * (inIndex + outIndex * inputChannel);
      const float *srcKernel = weightPtr + srcOffest;

      int64_t dstOffest = outIndex / KRENEL_DIM * inputC4 * KRENEL_SIZE + inIndex / KRENEL_DIM * KRENEL_SIZE;
      float *dstKernel = reorderedWeight + dstOffest;

      int offestX = outIndex % KRENEL_DIM;
      int offestY = inIndex % KRENEL_DIM;
      WeightUnitTransform(srcKernel, dstKernel, offestX, offestY);
    }
  }
}

int Convolution3x3::InitWeightBias(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  // reset inBias
  inBias = MallocBias(inputs, Vector<int64_t>{MSGN_UP4(outputs[0]->Channel())});

  // reset inWeight
  inWeight =
    new Tensor(DataType_DT_FLOAT, Vector<int64_t>{inputC4 * outputC4 * WEIGHT_SIZE}, Format_NCHW, nullptr);
  auto weightPtr = reinterpret_cast<float *>(GetWeight(inputs)->GetData());
  inWeight->MallocData();

  if (inputChannel % 4 != 0 || outputChannel % 4 != 0) {
    (void)memset(inWeight->GetData(), 0, inWeight->GetDataSize());
  }
  auto reorderedWeight = reinterpret_cast<float *>(inWeight->GetData());
  WeightTransform(reorderedWeight, weightPtr);

  GetWeight(inputs)->ResetData();

  return RET_OK;
}

int Convolution3x3::InitInTensor(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  // pre tiledBuffer
  int number = threadCount > 1 ? threadCount : 1;
  Vector<int64_t> dims = {number, CONVOLUTION_TILED_NUMBER, inputC4 + outputC4 + 1, INPUT_SIZE};
  tiledBuffer = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr);
  return RET_OK;
}

int Convolution3x3::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ConvBase::Init(inputs, outputs);
  auto ret = InitWeightBias(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv 3x3 Init weight bias failed!")
    return ret;
  }
  ret = InitInTensor(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Conv 3x3 Init In Tensor failed!")
    return ret;
  }
  return RET_OK;
}

void Convolution3x3::Multi(int computeUnit, int start, int end, const float *inputPtr, const float *inWeight,
                           float *outputPtr) const {
  if (computeUnit == CONVOLUTION_TILED_NUMBER) {
    for (int i = start; i < end; i++) {
      MSGemmFloatUnit_4(outputPtr + i * outputC4 * 4 * computeUnit, inputPtr + i * inputC4 * 4 * computeUnit,
                        inWeight + i * 16 * inputC4 * outputC4, static_cast<size_t>(inputC4),
                        static_cast<size_t>(computeUnit) * 4, static_cast<size_t>(outputC4), 0);
    }
  } else {
    for (int i = start; i < end; i++) {
      MSGemmFloatCommon_4(outputPtr + (i * outputC4) * computeUnit * 4, inputPtr + i * inputC4 * 4 * computeUnit,
                          inWeight + (i * outputC4) * inputC4 * 16, static_cast<size_t>(inputC4),
                          static_cast<size_t>(computeUnit) * 4, static_cast<size_t>(outputC4),
                          static_cast<size_t>(computeUnit), 0);
    }
  }
};

void Convolution3x3::ConcurrencyMulti(int computeUnit, const float *inputPtr, const float *inWeight, float *outputPtr) {
  for (int tId = 0; tId < threadCount; tId++) {
    const int step = UP_DIV(KRENEL_SIZE, threadCount);
    Multi(computeUnit, tId * step, MSMIN((tId + 1) * step, KRENEL_SIZE), inputPtr, inWeight, outputPtr);
  }
}

void Convolution3x3::Compute(const int tId, const int tileStart) {
  auto tempSrcPtr = reinterpret_cast<float *>(tiledBuffer->GetData()) + tId * tiledBuffer->Stride(0);
  for (int tIndex = tileStart; tIndex < tileEnd; tIndex += tileStep) {
    int xIndex = tIndex * CONVOLUTION_TILED_NUMBER;
    int xReamin = static_cast<int>(totalCount) - xIndex;
    int computeUnit = xReamin > CONVOLUTION_TILED_NUMBER ? CONVOLUTION_TILED_NUMBER : xReamin;
    auto tempDstPtr = tempSrcPtr + computeUnit * INPUT_SIZE * inputC4;
    auto blockPtr = tempSrcPtr + computeUnit * INPUT_SIZE * (inputC4 + outputC4);

    // Input Transform
    InputTransform(xIndex, computeUnit, inputPtr, tempSrcPtr, blockPtr);

    // Multi
    if (threadCount != tileStep) {
      ConcurrencyMulti(computeUnit, tempSrcPtr, reinterpret_cast<float *>(inWeight->GetData()), tempDstPtr);
    } else {
      Multi(computeUnit, 0, KRENEL_SIZE, tempSrcPtr, reinterpret_cast<float *>(inWeight->GetData()), tempDstPtr);
    }

    // Output Transform
    OutputTransform(xIndex, computeUnit, tempDstPtr, outputPtr, blockPtr);
  }
}
void Convolution3x3::PostCompute(const int tId) {
  int64_t channelStep = UP_DIV(outputC4, threadCount);
  int64_t channelStart = channelStep * tId;
  int64_t channelNum = MSMIN((int64_t)channelStep * (tId + 1), outputC4) - channelStart;
  if (channelNum > 0) {
    postFunction(outputPtr + channelStart * outputHeight * outputWidth * 4,
                 reinterpret_cast<float *>(inBias->GetData()) + 4 * channelStart,
                 static_cast<size_t>(outputWidth * outputHeight), static_cast<size_t>(channelNum));
  }
}

int Convolution3x3Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto conv = (Convolution3x3 *)cdata;

  conv->Compute(task_id, task_id);
  return RET_OK;
}

int Convolution3x3PostRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto conv = (Convolution3x3 *)cdata;

  conv->PostCompute(task_id);
  return RET_OK;
}

int Convolution3x3::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_LOGD("buildin ops: Convolution3x3");
  auto result = PreExecute(inputs, outputs);
  if (result != RET_OK) {
    MS_LOGE("in Convolution3x3 Execute PreExecute failed, error:%d", result);
    return RET_ERROR;
  }

  auto input = inputs[0];
  auto output = outputs[0];
  tiledBuffer->MallocData(ctx_->allocator);
  wUnit = UP_DIV(outputWidth, 2);
  hUnit = UP_DIV(outputHeight, 2);
  totalCount = hUnit * wUnit;

  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    inputPtr = reinterpret_cast<float *>(input->GetData()) + batchIndex * input->GetElementSize() / input->Batch();
    outputPtr = reinterpret_cast<float *>(output->GetData()) + batchIndex * output->GetElementSize() / output->Batch();

    int tileCount = UP_DIV(static_cast<int>(totalCount), CONVOLUTION_TILED_NUMBER);
    if (tileCount >= threadCount) {
      tileStep = threadCount;
      tileEnd = tileCount / threadCount * threadCount;
      auto ret = LiteBackendParallelLaunch(Convolution3x3Run, this, threadCount);
      if (ret != RET_OK) {
        tiledBuffer->FreeData();
        return ret;
      }
    }

    if (tileCount % threadCount != 0) {
      tileStep = 1;
      tileEnd = tileCount;
      Compute(0, tileCount / threadCount * threadCount);
    }

    auto ret = LiteBackendParallelLaunch(Convolution3x3PostRun, this, threadCount);
    if (ret != RET_OK) {
      tiledBuffer->FreeData();
      return ret;
    }
  }

  result = PostExecute(inputs, outputs);
  if (result != RET_OK) {
    MS_LOGE("in Convolution3x3 Execute PostExecute failed, error:%d", result);
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
