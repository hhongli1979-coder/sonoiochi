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

#include "convolution_depthwise_fp32.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
ConvolutionDepthwise::ConvolutionDepthwise(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                           const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc)
    : OpConvDw(inputs, outputs, opDef, ctx, desc) {}

ConvolutionDepthwise::~ConvolutionDepthwise() {
  if (reorderedWeight != nullptr) {
    delete reorderedWeight;
    reorderedWeight = nullptr;
  }
  if (biasPtr != nullptr) {
    delete biasPtr;
    biasPtr = nullptr;
  }
}

int ConvolutionDepthwise::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ConvBase::Init(inputs, outputs);
  InitParameters();
  InitBorder();

  return RET_OK;
}

void ConvolutionDepthwise::InitBorder() {
  left = static_cast<int64_t>(ceil(padW * 1.0 / strideW));
  left = MSMAX(left, 0);
  left = MSMIN(left, outputWidth - 1);
  right = static_cast<int64_t>(floor((inputWidth + padW - kernelW * dilateW) * 1.0 / strideW) + 1);
  right = MSMIN(right, outputWidth);
  right = MSMAX(left, right);
  top = static_cast<int64_t>(ceil(padH * 1.0 / strideH));
  top = MSMAX(top, 0);
  top = MSMIN(top, outputHeight - 1);
  bottom = static_cast<int64_t>(floor((inputHeight + padH - kernelH * dilateH) * 1.0 / strideH) + 1);
  bottom = MSMIN(bottom, outputHeight);
  bottom = MSMAX(top, bottom);
}

void ConvolutionDepthwise::InitBiasWeight(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  // reset bias
  auto biasTensor = MallocBias(inputs, {UP_DIV(outputChannel, 4), 4});
  biasPtr = (float *)biasTensor->GetData();
  biasTensor->SetData(nullptr);
  delete biasTensor;

  // reset weight
  int64_t kernelSize = outputC4 * 4 * kernelW * kernelH;
  reorderedWeight = new Tensor(DataType_DT_FLOAT, Vector<int64_t>{kernelSize}, inputs.at(1)->GetFormat(), nullptr);
  reorderedWeight->MallocData();
  // reorder weight from whc -> pwhc4
  MSPackC4((float *)reorderedWeight->GetData(), (float *)weight->GetData(), static_cast<size_t>(kernelH * kernelW),
           static_cast<size_t>(outputChannel));
  GetWeight(inputs)->ResetData();
}

void ConvolutionDepthwise::InitParameters() {
  dst_z_step = outputWidth * outputHeight * 4;
  src_z_step = inputWidth * inputHeight * 4;
  dst_y_step = outputWidth * 4;
  src_y_step = inputWidth * 4;
  dilateY_step = dilateH * inputWidth * 4;
  dilateX_step = dilateW * 4;
  weight_z_step = kernelH * kernelW * 4;
  mThreadNum = std::min(threadCount, (int)outputC4);
}

int ConvolutionDepthwise::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ConvBase::Init(inputs, outputs);
  InitBiasWeight(inputs, outputs);
  InitParameters();
  InitBorder();
  return 0;
}

void ConvolutionDepthwise::ComputeBorder(float *dst_z, const float *src_z, const float *weight_dz, int64_t L, int64_t T,
                                         int64_t R, int64_t B) const {
  for (int64_t dy = T; dy < B; ++dy) {
    float *dst_y = dst_z + dy * dst_y_step;
    int64_t srcStartY = dy * strideH - padH;
    const float *src_dy = src_z + srcStartY * src_y_step;
    int64_t sfy = MSMAX(0, (UP_DIV(-srcStartY, dilateH)));
    int64_t efy = MSMIN(kernelH, UP_DIV(inputHeight - srcStartY, dilateH));
    if (R <= L) {
      return;
    }
    for (int64_t dx = L; dx < R; ++dx) {
      float *dst_x = dst_y + 4 * dx;
      int64_t srcStartX = dx * strideW - padW;
      const float *src_dx = src_dy + srcStartX * 4;
      int64_t sfx = MSMAX(0, (UP_DIV(-srcStartX, dilateW)));
      int64_t efx = MSMIN(kernelW, UP_DIV(inputWidth - srcStartX, dilateW));
      MSConvRunForUnitDepthWise(dst_x, src_dx + (sfx * dilateW + sfy * dilateH * inputWidth) * 4,
                                weight_dz + 4 * (kernelW * sfy + sfx), static_cast<size_t>(efx - sfx),
                                static_cast<size_t>(efy - sfy), static_cast<size_t>(4 * kernelW),
                                static_cast<size_t>(dilateX_step), static_cast<size_t>(dilateY_step));
    }
  }
}

int ConvolutionDepthwiseRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *depthwise = (ConvolutionDepthwise *)cdata;
  depthwise->Compute(task_id);
  return 0;
}

int ConvolutionDepthwise::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  auto ret = PreExecute(inputs, outputs);
  if (ret != RET_OK) {
    return RET_ERROR;
  }

  ret = LiteBackendParallelLaunch(ConvolutionDepthwiseRun, this, mThreadNum);
  if (ret != RET_OK) {
    return RET_ERROR;
  }

  ret = PostExecute(inputs, outputs);
  if (ret != RET_OK) {
    return RET_ERROR;
  }
  return 0;
}

void ConvolutionDepthwise::Compute(int tId) {
  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    auto dstOrigin = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto srcOrigin = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();

    for (int dz = tId; dz < outputC4; dz += mThreadNum) {
      float *dst_z = dstOrigin + dst_z_step * dz;
      const float *src_z = srcOrigin + src_z_step * dz;
      float *bias_z = biasPtr + 4 * dz;
      const float *weight_dz = ((float *)reorderedWeight->GetData()) + dz * weight_z_step;

      ComputeBorder(dst_z, src_z, weight_dz, 0, 0, outputWidth, top);
      ComputeBorder(dst_z, src_z, weight_dz, 0, bottom, outputWidth, outputHeight);
      ComputeBorder(dst_z, src_z, weight_dz, 0, top, left, bottom);
      ComputeBorder(dst_z, src_z, weight_dz, right, top, outputWidth, bottom);

      if (right > left && bottom > top) {
        MSConvRunForLineDepthwise(dst_z + top * dst_y_step + left * 4,
                                  src_z + (top * strideH - padH) * src_y_step + (left * strideW - padW) * 4, weight_dz,
                                  right - left, strideW * 4, kernelW, kernelH, dilateX_step, dilateY_step, bottom - top,
                                  src_y_step * strideH, dst_y_step);
      }

      postFunction(dst_z, bias_z, outputWidth * outputHeight, 1);
    }
  }
}

extern "C" {
void MSConvDwF23MulTransUnit(float **cacheLine, const float *weigth, float *dest, size_t ow);
void MSConvDwF23SourceTransUnit(const float *source, float *dest, size_t unit);
}

static void _multiAndDestTransformCommon(float **cacheLine, const float *weigth, float *dest, int cacheLineSize,
                                         int ow) {
  int unit = ow / 2;
  for (int x = 0; x < unit; ++x) {
    auto offset = 4 * 4 * x;
    Float4 m0 = 0.0f;
    Float4 m1 = 0.0f;
    Float4 m2 = 0.0f;
    Float4 m3 = 0.0f;

    for (int i = 0; i < cacheLineSize; ++i) {
      m0 = m0 + Float4::GetValue(weigth + i * 16 + 4 * 0) * Float4::GetValue(cacheLine[i] + offset + 4 * 0);
      m1 = m1 + Float4::GetValue(weigth + i * 16 + 4 * 1) * Float4::GetValue(cacheLine[i] + offset + 4 * 1);
      m2 = m2 + Float4::GetValue(weigth + i * 16 + 4 * 2) * Float4::GetValue(cacheLine[i] + offset + 4 * 2);
      m3 = m3 + Float4::GetValue(weigth + i * 16 + 4 * 3) * Float4::GetValue(cacheLine[i] + offset + 4 * 3);
    }

    auto o0 = m0 + m1 + m2;
    auto o1 = m1 - m2 + m3;
    Float4::SetValue(dest + 8 * x + 0 * 4, o0);
    Float4::SetValue(dest + 8 * x + 1 * 4, o1);
  }
  if (unit * 2 < ow) {
    auto offset = 4 * 4 * unit;
    Float4 m0 = 0.0f;
    Float4 m1 = 0.0f;
    Float4 m2 = 0.0f;

    for (int i = 0; i < cacheLineSize; ++i) {
      m0 = m0 + Float4::GetValue(weigth + i * 16 + 4 * 0) * Float4::GetValue(cacheLine[i] + offset + 4 * 0);
      m1 = m1 + Float4::GetValue(weigth + i * 16 + 4 * 1) * Float4::GetValue(cacheLine[i] + offset + 4 * 1);
      m2 = m2 + Float4::GetValue(weigth + i * 16 + 4 * 2) * Float4::GetValue(cacheLine[i] + offset + 4 * 2);
    }

    auto o0 = m0 + m1 + m2;
    Float4::SetValue(dest + 8 * unit + 0 * 4, o0);
  }
}

static void _sourceTransformCommon(const float *source, float *dest, int unit, int iw, int pad, int su, int eu) {
  for (int x = 0; x < su; ++x) {
    auto dstX = dest + 4 * 4 * x;
    auto sx = x * 2 - pad;
    auto ex = sx + 4;

    auto clampSx = std::max(sx, 0);
    auto clampEx = std::min(ex, iw);

    Float4 v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = clampSx; i < clampEx; ++i) {
      v[i - sx] = Float4::GetValue(source + 4 * i);
    }
    auto m0 = v[0] - v[2];
    auto m1 = v[1] + v[2];
    auto m2 = v[2] - v[1];
    auto m3 = v[3] - v[1];

    Float4::SetValue(dstX + 4 * 0, m0);
    Float4::SetValue(dstX + 4 * 1, m1);
    Float4::SetValue(dstX + 4 * 2, m2);
    Float4::SetValue(dstX + 4 * 3, m3);
  }
  MSConvDwF23SourceTransUnit(source + 4 * (su * 2 - pad), dest + 4 * 4 * su, eu - su);

  for (int x = eu; x < unit; ++x) {
    auto dstX = dest + 4 * 4 * x;
    auto sx = x * 2 - pad;
    auto ex = sx + 4;

    auto clampSx = std::max(sx, 0);
    auto clampEx = std::min(ex, iw);

    Float4 v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = clampSx; i < clampEx; ++i) {
      v[i - sx] = Float4::GetValue(source + 4 * i);
    }
    auto m0 = v[0] - v[2];
    auto m1 = v[1] + v[2];
    auto m2 = v[2] - v[1];
    auto m3 = v[3] - v[1];

    Float4::SetValue(dstX + 4 * 0, m0);
    Float4::SetValue(dstX + 4 * 1, m1);
    Float4::SetValue(dstX + 4 * 2, m2);
    Float4::SetValue(dstX + 4 * 3, m3);
  }
}

#ifndef MS_USE_NEON

void MSConvDwF23MulTransUnit(float **cacheLine, const float *weigth, float *dest, size_t ow) {
  _multiAndDestTransformCommon(cacheLine, weigth, dest, 3, ow);
}

void MSConvDwF23SourceTransUnit(const float *source, float *dest, size_t unit) {
  for (size_t x = 0; x < unit; ++x) {
    auto dstX = dest + 4 * 4 * x;
    auto sx = x * 2;
    Float4 v[4];
    for (int i = 0; i < 4; ++i) {
      v[i] = Float4::GetValue(source + 4 * sx + 4 * i);
    }
    auto m0 = v[0] - v[2];
    auto m1 = v[1] + v[2];
    auto m2 = v[2] - v[1];
    auto m3 = v[3] - v[1];

    Float4::SetValue(dstX + 4 * 0, m0);
    Float4::SetValue(dstX + 4 * 1, m1);
    Float4::SetValue(dstX + 4 * 2, m2);
    Float4::SetValue(dstX + 4 * 3, m3);
  }
}

#endif

ConvolutionDepthwise3x3::~ConvolutionDepthwise3x3() {
  if (mCacheLine != nullptr) {
    delete mCacheLine;
    mCacheLine = nullptr;
  }
}

int ConvolutionDepthwise3x3::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (mCacheLine != nullptr) {
    delete mCacheLine;
    mCacheLine = nullptr;
  }
  ConvBase::Init(inputs, outputs);
  InitParameters();
  return RET_OK;
}

void ConvolutionDepthwise3x3::InitBiasWeight(const Vector<Tensor *> &inputs,
                                             const Vector<Tensor *> &outputs) {
  auto biasTensor = MallocBias(inputs, {UP_DIV(outputChannel, 4), 4});
  biasPtr = (float *)biasTensor->GetData();
  biasTensor->SetData(nullptr);
  delete biasTensor;

  // reset weight
  auto channel = outputs[0]->Channel();
  auto channelC4 = UP_DIV(channel, 4);
  reorderedWeight = new Tensor(DataType_DT_FLOAT, {channelC4, 3, 4, 4}, inputs.at(1)->GetFormat(), nullptr);
  reorderedWeight->MallocData();

  /* 1D-Winograd F(2,3) and tiling */
  for (int c = 0; c < channel; ++c) {
    auto cIndex = c / 4;
    auto cRemain = c % 4;
    auto weightDstZ = ((float *)reorderedWeight->GetData()) + cIndex * 4 * 4 * 3 + cRemain;
    auto weightSrcZ = ((float *)weight->GetData()) + c * 9;
    for (int y = 0; y < 3; ++y) {
      auto k0 = weightSrcZ[3 * y + 0];
      auto k1 = weightSrcZ[3 * y + 1];
      auto k2 = weightSrcZ[3 * y + 2];

      auto m0 = k0;
      auto m1 = 0.5f * (k0 + k1 + k2);
      auto m2 = 0.5f * (k0 - k1 + k2);
      auto m3 = k2;

      weightDstZ[y * 16 + 4 * 0] = m0;
      weightDstZ[y * 16 + 4 * 1] = m1;
      weightDstZ[y * 16 + 4 * 2] = m2;
      weightDstZ[y * 16 + 4 * 3] = m3;
    }
  }
}

void ConvolutionDepthwise3x3::InitParameters() {
  mThreadNum = threadCount;
  auto owUnit = UP_DIV(outputWidth, 2);
  // 3 cacheline, 4 is the unit of transform
  mCacheLine = new Tensor(DataType_DT_FLOAT, {mThreadNum, 3, owUnit * 4, 4}, Format_NCHW, nullptr);
  mCacheLine->MallocData();
  (void)memset(mCacheLine->GetData(), 0, mCacheLine->GetDataSize());

  mSourceStartX = UP_DIV(static_cast<int>(padW), 2);
  mSourceEndX = static_cast<int>(MSMAX((inputWidth + padW - 4) / 2, mSourceStartX));

  // test
  /*oy-padH>=0*/
  middelYStart = static_cast<int>(padH);

  /*oy-padH+3-1 < inputHeight*/
  middelYEnd = static_cast<int>(MSMAX(inputHeight - 2 + padH, middelYStart));
  maxKernelH = static_cast<int>(MSMIN(padH + inputHeight, 3));
}

int ConvolutionDepthwise3x3::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  ConvBase::Init(inputs, outputs);
  InitBiasWeight(inputs, outputs);
  InitParameters();
  return RET_OK;
}

void ConvolutionDepthwise3x3::ComputeTop(float *outputZ, float *kernelZ, float *cacheLine[3]) {
  for (int y = 0; y < middelYStart; ++y) {
    auto outputY = outputZ + y * 4 * outputWidth;
    int64_t cacheLineSize = y - padH + maxKernelH;
    if (cacheLineSize <= 0) {
      size_t dataSize = 4 * outputWidth * sizeof(float);
      (void)memset(outputY, 0, dataSize);
      continue;
    }
    auto kernelPtr = kernelZ + (maxKernelH - cacheLineSize) * 16;
    _multiAndDestTransformCommon(cacheLine, kernelPtr, outputY, static_cast<int>(cacheLineSize),
                                 static_cast<int>(outputWidth));
  }
}

void ConvolutionDepthwise3x3::ComputeMid(float *inputZ, float *outputZ, float *kernelZ, float *cacheLine[3]) {
  for (int64_t y = middelYStart; y < middelYEnd; ++y) {
    auto outputY = outputZ + y * 4 * outputWidth;
    auto iy = y - padH + 2;
    _sourceTransformCommon(inputZ + 4 * iy * inputWidth, cacheLine[2], owUnit, inputWidth, padW, mSourceStartX,
                           mSourceEndX);

    MSConvDwF23MulTransUnit(cacheLine, kernelZ, outputY, outputWidth);

    auto temp = cacheLine[0];
    cacheLine[0] = cacheLine[1];
    cacheLine[1] = cacheLine[2];
    cacheLine[2] = temp;
  }
}

void ConvolutionDepthwise3x3::ComputeBottom(float *outputZ, float *kernelZ, float *cacheLine[3]) {
  for (int y = middelYEnd; y < outputHeight; ++y) {
    auto outputY = outputZ + y * 4 * outputWidth;
    int64_t cacheLineSize = (inputHeight - y + padH);
    if (cacheLineSize <= 0) {
      size_t dataSize = 4 * outputWidth * sizeof(float);
      (void)memset(outputY, 0, dataSize);
      continue;
    }
    _multiAndDestTransformCommon(cacheLine, kernelZ, outputY, cacheLineSize, outputWidth);
    cacheLine[0] = cacheLine[1];
    cacheLine[1] = cacheLine[2];
  }
}

void ConvolutionDepthwise3x3::Compute(int tId) {
  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    auto dstOrigin = (float *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    auto srcOrigin = (float *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
    int cacheLineStride0 = mCacheLine->GetElementSize() / mCacheLine->GetDims()[0];
    auto cacheLineStart = (float *)(mCacheLine->GetData()) + tId * cacheLineStride0;
    for (int z = tId; z < channelC4; z += mThreadNum) {
      auto inputZ = srcOrigin + 4 * z * inputWidth * inputHeight;
      auto outputZ = dstOrigin + 4 * z * outputWidth * outputHeight;

      int weightStride0 = reorderedWeight->GetElementSize() / reorderedWeight->GetDims()[0];
      auto kernelZ = kernelOrigin + z * weightStride0;
      auto cacheLine0 = cacheLineStart + 16 * owUnit * 0;
      auto cacheLine1 = cacheLineStart + 16 * owUnit * 1;
      auto cacheLine2 = cacheLineStart + 16 * owUnit * 2;

      float *cacheLine[3] = {cacheLine0, cacheLine1, cacheLine2};

      /* Init
      / initSize 2 owUnit ow/2 mSourceStartX padW/2 (int)(inputWidth + padW - 4) / 2 */
      for (int i = 0; i < initSize; ++i) {
        _sourceTransformCommon(inputZ + i * inputWidth * 4, cacheLine[i], owUnit, inputWidth, padW, mSourceStartX,
                               mSourceEndX);
      }

      /* Compute Top */
      ComputeTop(outputZ, kernelZ, cacheLine);

      /* Compute Mid */
      ComputeMid(inputZ, outputZ, kernelZ, cacheLine);

      /* Compute Bottom */
      ComputeBottom(outputZ, kernelZ, cacheLine);

      postFunction(outputZ, biasPtr + 4 * z, outputWidth * outputHeight, 1);
    }
  }
}

int ConvolutionDepthwise3_3Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *depthwise = (ConvolutionDepthwise3x3 *)cdata;
  depthwise->Compute(task_id);
  return 0;
}

int ConvolutionDepthwise3x3::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);
  auto input = GetInput(inputs);

  channelC4 = UP_DIV(input->Channel(), 4);
  initSize = std::min((int)input->Height(), 2);
  owUnit = UP_DIV(static_cast<int>(outputWidth), 2);
  kernelOrigin = (float *)reorderedWeight->GetData();

  auto ret = LiteBackendParallelLaunch(ConvolutionDepthwise3_3Run, this, mThreadNum);
  if (ret != RET_OK) {
    MS_LOGE("in ConvolutionDepthwise3x3 Execute failed, error:%d", ret);
    return RET_ERROR;
  }

  ret = PostExecute(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("in ConvolutionDepthwise3x3 Execute failed, error:%d", ret);
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
