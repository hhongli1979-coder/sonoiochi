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

#include <cmath>
#include <cstring>
#include "csrc/operator/cpu/common/op_float4.h"
#include "csrc/operator/cpu/common/winograd_utils.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"
#include "common_c/utils.h"

#define MAX_UNIT 8
#define MIN_UNIT 2

namespace mindspore {
namespace predict_c {
static void InputTransformUnit4x4(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);

  Float4 dst0 = src0 - src2 * 4.f;
  Float4 dst1 = src1 + src2 * 2.f;
  Float4 dst2 = src2 * 2.f - src1;
  Float4 dst3 = src3 - src1 * 0.25f;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
}

static void InputTransformUnit8x8(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 - src2 * 5.4444446563720703f + src4 * 6.2222223281860352f - src6 * 1.7777777910232544f;

  Float4 dst1 = src1 * 1.5000000f + src2 * 3.0000000f - src3 * 2.1666667461395264f - src4 * 4.3333334922790527f +
                src5 * 0.6666666865348816f + src6 * 1.3333333730697632f;
  Float4 dst2 = src2 * 3.0000000f - src1 * 1.5000000f + src3 * 2.1666667461395264f - src4 * 4.3333334922790527f -
                src5 * 0.6666666865348816f + src6 * 1.3333333730697632f;

  Float4 dst3 = (src3 + src4) * 1.3333333730697632f - (src1 + src2) * 0.3000000f - (src5 + src6) * 0.5333333611488342f;
  Float4 dst4 = (src4 - src3) * 1.3333333730697632f + (src1 - src2) * 0.3000000f + (src5 - src6) * 0.5333333611488342f;

  Float4 dst5 = src1 * 0.0333333350718021f + src2 * 0.0222222227603197f - src3 * 0.1666666716337204f -
                src4 * 0.1111111119389534f + src5 * 0.1333333402872086f + src6 * 0.0888888910412788f;
  Float4 dst6 = src2 * 0.0222222227603197f - src1 * 0.0333333350718021f + src3 * 0.1666666716337204f -
                src4 * 0.1111111119389534f - src5 * 0.1333333402872086f + src6 * 0.0888888910412788f;

  Float4 dst7 = src3 * 3.0625000f - src1 * 0.5625000f - src5 * 3.5f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
  Float4::SetValue(dstStart + 4 * dstStep, dst4);
  Float4::SetValue(dstStart + 5 * dstStep, dst5);
  Float4::SetValue(dstStart + 6 * dstStep, dst6);
  Float4::SetValue(dstStart + 7 * dstStep, dst7);
}

static void OutputTransformUnit4x2(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);

  Float4 dst0 = src0 + src1 + src2;
  Float4 dst1 = (src1 - src2) * 0.5f + src3;
  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
}

static void OutputTransformUnit4x3(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);

  Float4 dst0 = src0 + src1 + src2;
  Float4 dst1 = (src1 - src2) * 0.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3;
  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
}

static void OutputTransformUnit8x2(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  auto dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  auto dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
}

static void OutputTransformUnit8x3(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  Float4 dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3 + src4 + (src5 + src6) * 2.25f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
}

static void OutputTransformUnit8x4(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  Float4 dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3 + src4 + (src5 + src6) * 2.25f;
  Float4 dst3 = (src1 - src2) * 0.125f + (src3 - src4) + (src5 - src6) * 3.375f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
}

static void OutputTransformUnit8x5(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  Float4 dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3 + src4 + (src5 + src6) * 2.25f;
  Float4 dst3 = (src1 - src2) * 0.125f + (src3 - src4) + (src5 - src6) * 3.375f;
  Float4 dst4 = (src1 + src2) * 0.0625f + (src3 + src4) + (src5 + src6) * 5.0625f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
  Float4::SetValue(dstStart + 4 * dstStep, dst4);
}

static void OutputTransformUnit8x6(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  Float4 dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3 + src4 + (src5 + src6) * 2.25f;
  Float4 dst3 = (src1 - src2) * 0.125f + (src3 - src4) + (src5 - src6) * 3.375f;
  Float4 dst4 = (src1 + src2) * 0.0625f + (src3 + src4) + (src5 + src6) * 5.0625f;
  Float4 dst5 = (src1 - src2) * 0.03125f + (src3 - src4) + (src5 - src6) * 7.59375f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
  Float4::SetValue(dstStart + 4 * dstStep, dst4);
  Float4::SetValue(dstStart + 5 * dstStep, dst5);
}

static void OutputTransformUnit8x7(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep) {
  Float4 src0 = Float4::GetValue(srcBlock + 0 * srcStep);
  Float4 src1 = Float4::GetValue(srcBlock + 1 * srcStep);
  Float4 src2 = Float4::GetValue(srcBlock + 2 * srcStep);
  Float4 src3 = Float4::GetValue(srcBlock + 3 * srcStep);
  Float4 src4 = Float4::GetValue(srcBlock + 4 * srcStep);
  Float4 src5 = Float4::GetValue(srcBlock + 5 * srcStep);
  Float4 src6 = Float4::GetValue(srcBlock + 6 * srcStep);
  Float4 src7 = Float4::GetValue(srcBlock + 7 * srcStep);

  Float4 dst0 = src0 + src1 + src2 + src3 + src4 + src5 + src6;
  Float4 dst1 = (src1 - src2) * 0.5f + src3 - src4 + (src5 - src6) * 1.5f;
  Float4 dst2 = (src1 + src2) * 0.25f + src3 + src4 + (src5 + src6) * 2.25f;
  Float4 dst3 = (src1 - src2) * 0.125f + (src3 - src4) + (src5 - src6) * 3.375f;
  Float4 dst4 = (src1 + src2) * 0.0625f + (src3 + src4) + (src5 + src6) * 5.0625f;
  Float4 dst5 = (src1 - src2) * 0.03125f + (src3 - src4) + (src5 - src6) * 7.59375f;
  Float4 dst6 = (src1 + src2) * 0.0156250f + (src3 + src4) + (src5 + src6) * 11.3906250f + src7;

  Float4::SetValue(dstStart + 0 * dstStep, dst0);
  Float4::SetValue(dstStart + 1 * dstStep, dst1);
  Float4::SetValue(dstStart + 2 * dstStep, dst2);
  Float4::SetValue(dstStart + 3 * dstStep, dst3);
  Float4::SetValue(dstStart + 4 * dstStep, dst4);
  Float4::SetValue(dstStart + 5 * dstStep, dst5);
  Float4::SetValue(dstStart + 6 * dstStep, dst6);
}

bool WinogradUtils::IfUseWinograd(const mindspore::predict_c::Conv2D *params) {
  if (params->kernelH() != params->kernelW() || params->kernelH() <= 1) {
    return false;
  }
  if (params->dilateW() != 1 || params->dilateH() != 1) {
    return false;
  }
  if (params->strideW() != 1 || params->strideH() != 1) {
    return false;
  }
  return true;
}

int WinogradUtils::ChooseWinogradUnit(const mindspore::predict_c::OpDef *opdef,
                                      const Vector<mindspore::predict_c::Tensor *> &inputs,
                                      const Vector<mindspore::predict_c::Tensor *> &outputs, int threadNumber) {
  if (inputs.size() == 0) {
    MS_LOGE("Input tensors are empty!");
    return RET_ERROR;
  }
  const Conv2D *parameter = opdef->attr_as_Conv2D();
  auto outputTensor = outputs[0];

  int64_t ow = outputTensor->Width();
  int64_t oh = outputTensor->Height();
  int64_t oc = outputTensor->Channel();

  int64_t unit2 = UP_DIV(ow * oh, CONVOLUTION_TILED_NUMBER * threadNumber);

  int maxUnit = static_cast<int>(::sqrtf(static_cast<float>(unit2)));
  maxUnit = std::min(maxUnit, MAX_UNIT);
  maxUnit = std::max(maxUnit, MIN_UNIT);

  auto inputTensor = inputs[0];
  int64_t ic = inputTensor->Channel();
  auto kernelSize = parameter->kernelH();
  int unit = MIN_UNIT;
  float maxRate = 0.0f;
  float originCost = static_cast<float>(ow) * oh * static_cast<float>(ic) * oc * kernelSize * kernelSize;
  std::set<int> supportSu{4, 8};
  for (int u = MIN_UNIT; u <= maxUnit; u++) {
    if (maxUnit < MIN_UNIT) {
      return RET_ERROR;
    }
    auto su = (u + kernelSize - 1);
    if (supportSu.find(su) == supportSu.end()) {
      continue;
    }
    if (nullptr == WinogradUtils::OutputTransform(su, u)) {
      continue;
    }
    /*Let F(6,3) be choosed when it can speed up from F(2,3) than 0.6*/
    float penalty = (su * su) / static_cast<float>(kernelSize * kernelSize) * 0.12f;
    float winogradCost = (2 * su * su * su * ic + su * su * ic * oc + 2 * su * u * u * oc) *
                         (UP_DIV(static_cast<float>(ow), u) * UP_DIV(static_cast<float>(oh), u));
    float reduceRate = originCost / winogradCost - penalty;

    if (reduceRate > maxRate) {
      maxRate = reduceRate;
      unit = u;
    }
  }
  if (maxRate < 1.0f) {
    return 0;
  }
  return unit;
}

static WinogradUtils::TransFunc outputTransformUnit[] = {
  nullptr,  // 0
  nullptr,  // 1
  OutputTransformUnit8x2,
  OutputTransformUnit8x3,
  OutputTransformUnit8x4,
  OutputTransformUnit8x5,
  OutputTransformUnit8x6,
  OutputTransformUnit8x7,
};

WinogradUtils::TransFunc WinogradUtils::InputTransform(int k, int w) {
  if (8 == k && 8 == w) {
    return InputTransformUnit8x8;
  }
  if (4 == k && 4 == w) {
    return InputTransformUnit4x4;
  }
  return nullptr;
}

WinogradUtils::TransFunc WinogradUtils::OutputTransform(int k, int h) {
  if (8 == k) {
    if (h <= 1 || h > 7) {
      return nullptr;
    }
    return outputTransformUnit[h];
  }
  if (2 == h && 4 == k) {
    return OutputTransformUnit4x2;
  }
  if (3 == h && 4 == k) {
    return OutputTransformUnit4x3;
  }
  return nullptr;
}

void WinogradUtils::MatrixG4x2(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 1.0f;
  vec[3] = 0.5f;
  vec[4] = 1.0f;
  vec[5] = -0.5f;
  vec[6] = 0.0f;
  vec[7] = 1.0f;
}

void WinogradUtils::MatrixGT2x4(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 0.0f;
  vec[4] = 0.0f;
  vec[5] = 0.5f;
  vec[6] = -0.5f;
  vec[7] = 1.0f;
}

void WinogradUtils::MatrixG8x2(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 1.0f;
  vec[3] = 0.5f;
  vec[4] = 1.0f;
  vec[5] = -0.5f;
  vec[6] = 1.0f;
  vec[7] = 1.0f;
  vec[8] = 1.0f;
  vec[9] = -1.0f;
  vec[10] = 1.0f;
  vec[11] = 1.5f;
  vec[12] = 1.0f;
  vec[13] = -1.5f;
  vec[14] = 0.0f;
  vec[15] = 1.0f;
}

void WinogradUtils::MatrixGT2x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.5f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 1.0f;
}

void WinogradUtils::MatrixG8x3(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 0.0f;
  vec[3] = 1.0f;
  vec[4] = 0.5f;
  vec[5] = 0.25f;
  vec[6] = 1.0f;
  vec[7] = -0.5f;
  vec[8] = 0.25f;
  vec[9] = 1.0f;
  vec[10] = 1.0f;
  vec[11] = 1.0f;
  vec[12] = 1.0f;
  vec[13] = -1.0f;
  vec[14] = 1.0f;
  vec[15] = 1.0f;
  vec[16] = 1.5f;
  vec[17] = 2.25f;
  vec[18] = 1.0f;
  vec[19] = -1.5f;
  vec[20] = 2.25f;
  vec[21] = 0.0f;
  vec[22] = 0.0f;
  vec[23] = 1.0f;
}

void WinogradUtils::MatrixGT3x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.0f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 0.0f;
  vec[16] = 0.0f;
  vec[17] = 0.25f;
  vec[18] = 0.25f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 2.25f;
  vec[22] = 2.25f;
  vec[23] = 1.0f;
}

void WinogradUtils::MatrixG8x4(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 0.0f;
  vec[3] = 0.0f;
  vec[4] = 1.0f;
  vec[5] = 0.5f;
  vec[6] = 0.25f;
  vec[7] = 0.125f;
  vec[8] = 1.0f;
  vec[9] = -0.5f;
  vec[10] = 0.25f;
  vec[11] = -0.125f;
  vec[12] = 1.0f;
  vec[13] = 1.0f;
  vec[14] = 1.0f;
  vec[15] = 1.0f;
  vec[16] = 1.0f;
  vec[17] = -1.0f;
  vec[18] = 1.0f;
  vec[19] = -1.0f;
  vec[20] = 1.0f;
  vec[21] = 1.5f;
  vec[22] = 2.25f;
  vec[23] = 3.375f;
  vec[24] = 1.0f;
  vec[25] = -1.5f;
  vec[26] = 2.25f;
  vec[27] = -3.375f;
  vec[28] = 0.0f;
  vec[29] = 0.0f;
  vec[30] = 0.0f;
  vec[31] = 1.0f;
}

void WinogradUtils::MatrixGT4x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.0f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 0.0f;
  vec[16] = 0.0f;
  vec[17] = 0.25f;
  vec[18] = 0.25f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 2.25f;
  vec[22] = 2.25f;
  vec[23] = 0.0f;
  vec[24] = 0.0f;
  ;
  vec[25] = 0.125f;
  vec[26] = -0.125f;
  vec[27] = 1.0f;
  vec[28] = -1.0f;
  vec[29] = 3.375f;
  vec[30] = -3.375f;
  vec[31] = 1.0f;
}

void WinogradUtils::MatrixG8x5(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 0.0f;
  vec[3] = 0.0f;
  vec[4] = 0.0f;
  vec[5] = 1.0f;
  vec[6] = 0.5f;
  vec[7] = 0.25f;
  vec[8] = 0.125f;
  vec[9] = 0.0625f;
  vec[10] = 1.0f;
  vec[11] = -0.5f;
  vec[12] = 0.25f;
  vec[13] = -0.125f;
  vec[14] = 0.0625f;
  vec[15] = 1.0f;
  vec[16] = 1.0f;
  vec[17] = 1.0f;
  vec[18] = 1.0f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = -1.0f;
  vec[22] = 1.0f;
  vec[23] = -1.0f;
  vec[24] = 1.0f;
  vec[25] = 1.0f;
  vec[26] = 1.5f;
  vec[27] = 2.25f;
  vec[28] = 3.375f;
  vec[29] = 5.0625f;
  vec[30] = 1.0f;
  vec[31] = -1.5f;
  vec[32] = 2.25f;
  vec[33] = -3.375f;
  vec[34] = 5.0625f;
  vec[35] = 0.0f;
  vec[36] = 0.0f;
  vec[37] = 0.0f;
  vec[38] = 0.0f;
  vec[39] = 1.0f;
}

void WinogradUtils::MatrixGT5x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.0f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 0.0f;
  vec[16] = 0.0f;
  vec[17] = 0.25f;
  vec[18] = 0.25f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 2.25f;
  vec[22] = 2.25f;
  vec[23] = 0.0f;
  vec[24] = 0.0f;
  vec[25] = 0.125f;
  vec[26] = -0.125f;
  vec[27] = 1.0f;
  vec[28] = -1.0f;
  vec[29] = 3.375f;
  vec[30] = -3.375f;
  vec[31] = 0.0f;
  vec[32] = 0.0f;
  vec[33] = 0.0625f;
  vec[34] = 0.0625f;
  vec[35] = 1.0f;
  vec[36] = 1.0f;
  vec[37] = 5.0625f;
  vec[38] = 5.0625f;
  vec[39] = 1.0f;
}

void WinogradUtils::MatrixG8x6(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 0.0f;
  vec[3] = 0.0f;
  vec[4] = 0.0f;
  vec[5] = 0.0f;
  vec[6] = 1.0f;
  vec[7] = 0.5f;
  vec[8] = 0.25f;
  vec[9] = 0.125f;
  vec[10] = 0.0625f;
  vec[11] = 0.03125f;
  vec[12] = 1.0f;
  vec[13] = -0.5f;
  vec[14] = 0.25f;
  vec[15] = -0.125f;
  vec[16] = 0.0625f;
  vec[17] = -0.03125f;
  vec[18] = 1.0f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 1.0f;
  vec[22] = 1.0f;
  vec[23] = 1.0f;
  vec[24] = 1.0f;
  vec[25] = -1.0f;
  vec[26] = 1.0f;
  vec[27] = -1.0f;
  vec[28] = 1.0f;
  vec[29] = -1.0f;
  vec[30] = 1.0f;
  vec[31] = 1.5f;
  vec[32] = 2.25f;
  vec[33] = 3.375f;
  vec[34] = 5.0625f;
  vec[35] = 7.59375f;
  vec[36] = 1.0f;
  vec[37] = -1.5f;
  vec[38] = 2.25f;
  vec[39] = -3.375f;
  vec[40] = 5.0625f;
  vec[41] = -7.59375f;
  vec[42] = 0.0f;
  vec[43] = 0.0f;
  vec[44] = 0.0f;
  vec[45] = 0.0f;
  vec[46] = 0.0f;
  vec[47] = 1.0f;
}

void WinogradUtils::MatrixGT6x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.0f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 0.0f;
  vec[16] = 0.0f;
  vec[17] = 0.25f;
  vec[18] = 0.25f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 2.25f;
  vec[22] = 2.25f;
  vec[23] = 0.0f;
  vec[24] = 0.0f;
  vec[25] = 0.125f;
  vec[26] = -0.125f;
  vec[27] = 1.0f;
  vec[28] = -1.0f;
  vec[29] = 3.375f;
  vec[30] = -3.375f;
  vec[31] = 0.0f;
  vec[32] = 0.0f;
  vec[33] = 0.0625f;
  vec[34] = 0.0625f;
  vec[35] = 1.0f;
  vec[36] = 1.0f;
  vec[37] = 5.0625f;
  vec[38] = 5.0625f;
  vec[39] = 0.0f;
  vec[40] = 0.0;
  vec[41] = 0.03125f;
  vec[42] = -0.03125f;
  vec[43] = 1.0f;
  vec[44] = -1.0f;
  vec[45] = 7.59375f;
  vec[46] = -7.59375f;
  vec[47] = 0.0f;
  vec[48] = 1.0f;
}

void WinogradUtils::MatrixG8x7(const Tensor *matrixG) {
  auto vec = static_cast<float *>(matrixG->GetData());
  vec[0] = 1.0f;
  vec[1] = 0.0f;
  vec[2] = 0.0f;
  vec[3] = 0.0f;
  vec[4] = 0.0f;
  vec[5] = 0.0f;
  vec[6] = 0.0f;
  vec[7] = 1.0f;
  vec[8] = 0.5f;
  vec[9] = 0.25f;
  vec[10] = 0.125f;
  vec[11] = 0.0625f;
  vec[12] = 0.03125f;
  vec[13] = 0.015625f;
  vec[14] = 1.0f;
  vec[15] = -0.5f;
  vec[16] = 0.25f;
  vec[17] = -0.125f;
  vec[18] = 0.0625f;
  vec[19] = -0.03125f;
  vec[20] = 0.015625f;
  vec[21] = 1.0f;
  vec[22] = 1.0f;
  vec[23] = 1.0f;
  vec[24] = 1.0f;
  vec[25] = 1.0f;
  vec[26] = 1.0f;
  vec[27] = 1.0f;
  vec[28] = 1.0f;
  vec[29] = -1.0f;
  vec[30] = 1.0f;
  vec[31] = -1.0f;
  vec[32] = 1.0f;
  vec[33] = -1.0f;
  vec[34] = 1.0f;
  vec[35] = 1.0f;
  vec[36] = 1.5f;
  vec[37] = 2.25f;
  vec[38] = 3.375f;
  vec[39] = 5.0625f;
  vec[40] = 7.59375f;
  vec[41] = 11.390625f;
  vec[42] = 1.0f;
  vec[43] = -1.5f;
  vec[44] = 2.25f;
  vec[45] = -3.375f;
  vec[46] = 5.0625f;
  vec[47] = -7.59375f;
  vec[48] = 11.390625f;
  vec[49] = 0.0f;
  vec[50] = 0.0f;
  vec[51] = 0.0f;
  vec[52] = 0.0f;
  vec[53] = 0.0f;
  vec[54] = 0.0f;
  vec[55] = 1.0f;
}

void WinogradUtils::MatrixGT7x8(const Tensor *matrixGT) {
  auto vec = static_cast<float *>(matrixGT->GetData());
  vec[0] = 1.0f;
  vec[1] = 1.0f;
  vec[2] = 1.0f;
  vec[3] = 1.0f;
  vec[4] = 1.0f;
  vec[5] = 1.0f;
  vec[6] = 1.0f;
  vec[7] = 0.0f;
  vec[8] = 0.0f;
  vec[9] = 0.5f;
  vec[10] = -0.5f;
  vec[11] = 1.0f;
  vec[12] = -1.0f;
  vec[13] = 1.5f;
  vec[14] = -1.5f;
  vec[15] = 0.0f;
  vec[16] = 0.0f;
  vec[17] = 0.25f;
  vec[18] = 0.25f;
  vec[19] = 1.0f;
  vec[20] = 1.0f;
  vec[21] = 2.25f;
  vec[22] = 2.25f;
  vec[23] = 0.0f;
  vec[24] = 0.0f;
  vec[25] = 0.125f;
  vec[26] = -0.125f;
  vec[27] = 1.0f;
  vec[28] = -1.0f;
  vec[29] = 3.375f;
  vec[30] = -3.375f;
  vec[31] = 0.0f;
  vec[32] = 0.0f;
  vec[33] = 0.0625f;
  vec[34] = 0.0625f;
  vec[35] = 1.0f;
  vec[36] = 1.0f;
  vec[37] = 5.0625f;
  vec[38] = 5.0625f;
  vec[39] = 0.0f;
  vec[40] = 0.0;
  vec[41] = 0.03125f;
  vec[42] = -0.03125f;
  vec[43] = 1.0f;
  vec[44] = -1.0f;
  vec[45] = 7.59375f;
  vec[46] = -7.59375f;
  vec[47] = 0.0f;
  vec[48] = 0.0f;
  vec[49] = 0.015625f;
  vec[50] = 0.015625f;
  vec[51] = 1.0f;
  vec[52] = 1.0f;
  vec[53] = 11.390625f;
  vec[54] = 11.390625f;
  vec[55] = 1.0f;
}
}  // namespace predict_c
}  // namespace mindspore
