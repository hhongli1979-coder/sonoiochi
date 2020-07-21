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

#include "convolution_common.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "csrc/op_registry.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
ConvolutionCommon::ConvolutionCommon(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                     const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpConv(inputs, outputs, opDef, ctx, desc) {}

ConvolutionCommon::~ConvolutionCommon() {
  if (reorderedWeight != nullptr) {
    delete reorderedWeight;
    reorderedWeight = nullptr;
  }

  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }
  if (biasPtr != nullptr) {
    delete biasPtr;
    biasPtr = nullptr;
  }
}

int ConvolutionCommon::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }

  Vector<Tensor *> newIn = inputs;
  newIn[1] = reorderedWeight;
  ConvBase::Init(newIn, outputs);

  auto ret = InitInTensor(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("conv comm resize init Intensor failed");
    return ret;
  }

  return RET_OK;
}

void ConvolutionCommon::Img2colGemm(const int tId) {
  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    auto srcPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    auto dstPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto stride = tiledBuffer->Stride(0);
    auto colBuffer = (float *)tiledBuffer->GetData() + stride * tId;

    int64_t tiledNum = UP_DIV(outputSize, CONVOLUTION_TILED_NUMBER);
    auto newThreadCount = std::min(threadCount, static_cast<int>(tiledNum));

    for (int c = tId; c < tiledNum; c += newThreadCount) {
      if (newThreadCount == 0) {
        return;
      }
      int computedIdx = c * CONVOLUTION_TILED_NUMBER;
      int computeUnit = std::min(((int)outputSize - computedIdx), CONVOLUTION_TILED_NUMBER);
      float *temDstPtr = dstPtr + computedIdx * 4;

      (void)memset(colBuffer, 0, stride * sizeof(float));

      for (int i = 0; i < computeUnit; ++i) {
        int index = computedIdx + i;
        int ox = index % outputWidth;
        int oy = index / outputWidth;
        int sxSta = ox * strideW - padW;
        int sySta = oy * strideH - padH;
        for (int ky = 0; ky < kernelH; ++ky) {
          auto sy = sySta + ky * dilateH;
          if (sy < 0 || sy >= inputHeight) {
            continue;
          }
          for (int kx = 0; kx < kernelW; ++kx) {
            auto sx = sxSta + kx * dilateW;
            if (sx < 0 || sx >= inputWidth) {
              continue;
            }
            auto src = srcPtr + sx * 4 + sy * 4 * inputWidth;
            auto dst = colBuffer + i * 4 + 4 * computeUnit * (kx + ky * kernelW);
            for (int sz = 0; sz < inputC4; ++sz) {
              Float4::SetValue(dst + 4 * computeUnit * kernelH * kernelW * sz, Float4::GetValue(src + inC4Block * sz));
            }
          }
        }
      }

      if (computeUnit == CONVOLUTION_TILED_NUMBER) {
        MSGemmFloatUnit_4(temDstPtr, colBuffer, weightPtr, static_cast<size_t>(inputC4 * kernelW * kernelH),
                          static_cast<size_t>(outC4Block), static_cast<size_t>(outputC4), 0);
      } else {
        MSGemmFloatCommon_4(temDstPtr, colBuffer, weightPtr, static_cast<size_t>(inputC4 * kernelW * kernelH),
                            static_cast<size_t>(outC4Block), static_cast<size_t>(outputC4),
                            static_cast<size_t>(computeUnit), 0);
      }
    }
  }  // for-loop for batch
}

void ConvolutionCommon::SlidingWindow(const int tId) {
  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    int left = 0, right = 0, top = 0, bottom = 0;
    GetBorder(left, right, top, bottom);
    if (right <= left || bottom <= top) {
      MS_LOGE("Get Error!");
      return;
    }

    auto dstPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto srcPtr = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    int newThreadCount = MSMIN(outputC4, threadCount);

    for (int c = tId; c < outputC4; c += newThreadCount) {
      if (newThreadCount == 0) {
        MS_LOGE("Zero offset of for loop causing dead loop!");
        return;
      }
      float *weightZPtr = weightPtr + c * weightOcZStep;
      float *dstZPtr = dstPtr + c * outC4Block;

      // top border
      ComputeBorder(0, 0, outputWidth, top, srcPtr, dstZPtr, weightZPtr);
      // bottom border
      ComputeBorder(0, bottom, outputWidth, outputHeight, srcPtr, dstZPtr, weightZPtr);
      // left border
      ComputeBorder(0, top, left, bottom, srcPtr, dstZPtr, weightZPtr);
      // right border
      ComputeBorder(right, top, outputWidth, bottom, srcPtr, dstZPtr, weightZPtr);
      if (bottom <= top) {
        continue;
      }
      for (int64_t idy = top; idy < bottom; ++idy) {
        int64_t srcY = idy * strideH - padH;
        float *dstY = dstZPtr + (outputWidth * 4 * idy) + left * 4;
        float *srcDy = srcPtr + (srcY * inputWidth * 4) + (left * strideW - padW) * 4;
        MSConvSlideWindowMiddle(
          dstY, srcDy, weightZPtr, static_cast<size_t>(right - left), static_cast<size_t>(strideWStep),
          static_cast<size_t>(inputC4), static_cast<size_t>(inC4Block), static_cast<size_t>(kernelW),
          static_cast<size_t>(kernelH), static_cast<size_t>(dilateWStep), static_cast<size_t>(dilateHStep), nullptr);
      }
    }
  }  // for-loop for batch
}

void ConvolutionCommon::GetBorder(int &left, int &right, int &top, int &bottom) const {
  left = static_cast<int>(ceil(padW * 1.0 / strideW));
  left = MSMAX(left, 0);
  left = static_cast<int>(MSMIN(left, outputWidth - 1));
  right = static_cast<int>(floor((inputWidth + padW - kernelW * dilateW) * 1.0 / strideW)) + 1;
  right = static_cast<int>(MSMIN(right, outputWidth));
  right = MSMAX(left, right);
  top = static_cast<int>(ceil(padH * 1.0 / strideH));
  top = MSMAX(top, 0);
  top = static_cast<int>(MSMIN(top, outputHeight - 1));
  bottom = static_cast<int>(floor((inputHeight + padH - kernelH * dilateH) * 1.0 / strideH)) + 1;
  bottom = static_cast<int>(MSMIN(bottom, outputHeight));
  bottom = MSMAX(top, bottom);
}

void ConvolutionCommon::ComputeBorder(int left, int top, int right, int bottom, float *srcPtr, float *dstZPtr,
                                      const float *weightZPtr) const {
  if (bottom <= top || right <= left) {
    return;
  }
  for (int idx = left; idx < right; ++idx) {
    int64_t srcX = idx * strideW - padW;
    float *srcDx = srcPtr + 4 * srcX;
    float *dstX = dstZPtr + 4 * idx;
    int64_t startX = MSMAX(0, (UP_DIV(-srcX, dilateW)));
    int64_t endX = MSMIN(kernelW, UP_DIV(inputWidth - srcX, dilateW));
    int64_t computeWidth = endX - startX;

    for (int idy = top; idy < bottom; ++idy) {
      int64_t srcY = idy * strideH - padH;
      float *dstY = dstX + outputWidth * 4 * idy;
      float *srcDy = srcDx + srcY * inputWidth * 4;

      int64_t startY = MSMAX(0, (UP_DIV(-srcY, dilateH)));
      int64_t endY = MSMIN(kernelH, UP_DIV(inputHeight - srcY, dilateH));

      float *srcUnit = srcDy + (startX * dilateWStep + startY * dilateHStep);
      const float *weightStart = weightZPtr + (16 * startX + weightYStep * startY);
      int64_t computeHeight = endY - startY;

      MSConvSlideWindowBorder(dstY, srcUnit, weightStart, static_cast<size_t>(inputC4), static_cast<size_t>(inC4Block),
                              static_cast<size_t>(computeWidth), static_cast<size_t>(computeHeight),
                              static_cast<size_t>(weightYStep), static_cast<size_t>(weightIcZStep),
                              static_cast<size_t>(dilateWStep), static_cast<size_t>(dilateHStep), nullptr);
    }
  }
}

void ConvolutionCommon::Compute(const int tId) {
  if (useSlidingWindow) {
    SlidingWindow(tId);
  } else {
    Img2colGemm(tId);
  }
}

void ConvolutionCommon::PostCompute(const int tId) {
  for (int batchIndex = 0; batchIndex < output->Batch(); batchIndex++) {
    auto dstPtr = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    int64_t ocStep = UP_DIV(outputC4, threadCount);
    int64_t ocStart = ocStep * tId;
    int64_t ocNum = MSMIN(ocStep * (tId + 1), outputC4) - ocStart;
    if (ocNum <= 0) {
      return;
    }
    auto tmpDstPtr = dstPtr + ocStart * outputSize * 4;
    auto tmpBiasPtr = biasPtr + ocStart * 4;
    postFunction(tmpDstPtr, tmpBiasPtr, static_cast<size_t>(outputSize), static_cast<size_t>(ocNum));
  }
}

int Conv2DRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *conv2D = (ConvolutionCommon *)cdata;
  conv2D->Compute(task_id);
  return 0;
}

int Conv2DPostRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *conv2D = (ConvolutionCommon *)cdata;
  conv2D->PostCompute(task_id);
  return RET_OK;
}

int ConvolutionCommon::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = PreExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PreExecute failed");
    return ret;
  }
  if (!useSlidingWindow) {
    tiledBuffer->MallocData();
  }
  ret = LiteBackendParallelLaunch(Conv2DRun, this, threadCount);
  if (ret != RET_OK) {
    if (!useSlidingWindow) {
      tiledBuffer->MallocData();
    }
    return ret;
  }

  ret = LiteBackendParallelLaunch(Conv2DPostRun, this, threadCount);
  if (ret != RET_OK) {
    if (!useSlidingWindow) {
      tiledBuffer->FreeData();
    }
    return ret;
  }
  if (!useSlidingWindow) {
    tiledBuffer->FreeData();
  }
  ret = PostExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PostExecute failed");
    return ret;
  }
  return RET_OK;
}

int ConvolutionCommon::InitWeightBias(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  int64_t vec[] = {UP_DIV(outputChannel, 4)};
  auto biasTensor = MallocBias(inputs, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])));
  biasPtr = (float*)malloc(biasTensor->GetDataSize());
  memcpy(biasPtr, biasTensor->GetData(), biasTensor->GetDataSize());
  delete biasTensor;
  auto weightTensor = inputs[1];
  int64_t init[] = {UP_DIV(outputChannel, 4), UP_DIV(inputChannel, 4), kernelW * kernelH, 16};
  reorderedWeight = new Tensor(DataType_DT_FLOAT, Vector<int64_t>(init, sizeof(init)/sizeof(init[0])), inputs.at(1)->GetFormat(), nullptr);
  reorderedWeight->MallocData();

  Unique_ptr<Tensor> tempWeight(new Tensor(DataType_DT_FLOAT, Vector<int64_t>(init, sizeof(init)/sizeof(init[0])), inputs.at(1)->GetFormat(), nullptr));
  tempWeight->MallocData();
  (void)memset(reinterpret_cast<float *>(reorderedWeight->GetData()), 0,
                  reorderedWeight->GetDataSize());
  ConvBase::reorderWeight(reinterpret_cast<float *>(reorderedWeight->GetData()),
                          reinterpret_cast<float *>(weightTensor->GetData()), inputChannel, outputChannel,
                          kernelW * kernelH, reinterpret_cast<float *>(tempWeight->GetData()));

  weightTensor->ResetData();

  return RET_OK;
}

int ConvolutionCommon::InitInTensor(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  weightPtr = (float *)weight->GetData();

  inC4Block = inputWidth * inputHeight * 4;
  outC4Block = outputWidth * outputHeight * 4;
  outputSize = outputWidth * outputHeight;

  weightYStep = kernelW * 16;
  weightIcZStep = kernelW * kernelH * 16;
  weightOcZStep = kernelH * kernelW * inputC4 * 16;

  dilateWStep = dilateW * 4;
  dilateHStep = inputWidth * dilateH * 4;
  strideWStep = strideW * 4;

  if (outputSize <= CONVOLUTION_TILED_NUMBER * 4 || outputC4 < 4 || inputC4 < 4) {
    useSlidingWindow = true;
  }

  if (!useSlidingWindow) {
    int64_t dims[] = {threadCount, ROUND_UP(CONVOLUTION_TILED_NUMBER, 4), inputC4 * kernelH * kernelW, 4};
    tiledBuffer = new Tensor(DataType_DT_FLOAT, Vector<int64_t >(dims, 4), Format_NCHW, nullptr);
  }
  return RET_OK;
}

int ConvolutionCommon::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = InitWeightBias(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ConvolutionCommon init weight bias failed");
    return ret;
  }
  Vector<Tensor *> newIn = inputs;
  newIn[1] = reorderedWeight;
  ConvBase::Init(newIn, outputs);

  ret = InitInTensor(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ConvolutionCommon init Intensor failed");
    return ret;
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
