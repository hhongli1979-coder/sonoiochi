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

#include "maxPooling_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
MaxPoolingUint8::MaxPoolingUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                                 const Vector<mindspore::predict_c::Tensor *> &outputs,
                                 const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                                 const mindspore::predict_c::OpDesc &desc)
    : OpPooling(inputs, outputs, opDef, ctx, desc) {
  threadCount = ctx->threadNum;
}

int MaxPoolingUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 2);
  MS_ASSERT(quantArgs.at(0) != nullptr);
  inputScale = quantArgs.at(0)->scale;
  inputZeroPoint = quantArgs.at(0)->zeroPoint;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  outputScale = quantArgs.at(1)->scale;
  outputZeroPoint = quantArgs.at(1)->zeroPoint;
  return RET_OK;
}

int MaxPoolingUint8Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto maxPooling = (MaxPoolingUint8 *)cdata;
  maxPooling->DoExecute(task_id);
  return RET_OK;
}

int MaxPoolingUint8::DoExecute(int tId) {
  const uint8_t minAsQuantized = 0;
  int xIndexStart = tId * countUnit;
  int realDstCount = MSMIN(outputPlane - xIndexStart, countUnit);
#if defined(MS_USE_NEON)
  float32_t tmp[4];
  float32x4_t inzp = vdupq_n_f32(inputZeroPoint);
  float32x4_t tscale = vdupq_n_f32(transScale);
  float32x4_t ozp = vdupq_n_f32(outputZeroPoint);
  float32x4_t umax = vdupq_n_f32(UINT8_MAX);
#endif

  for (int i = 0; i < realDstCount; i++) {
    int xIndex = xIndexStart + i;

    int outWidthIndex = xIndex % outWidth;
    int outHeightIndex = xIndex / outWidth;
    int inputWidthIndex = outWidthIndex * strideW - padCols;
    int inputHeightIndex = outHeightIndex * strideH - padRows;

    for (int channelIndex = 0; channelIndex < inputC4; channelIndex++) {
      uint8_t *outputTemp =
        (outputBatchPtr + outHeight * outWidth * channelIndex * 4 + (outHeightIndex * outWidth + outWidthIndex) * 4);
#if defined(MS_USE_NEON)
      float32x4_t maxTemp = vdupq_n_f32(0);
#else
      uint8_t maxTemp0 = std::numeric_limits<uint8_t>::min();
      uint8_t maxTemp1 = std::numeric_limits<uint8_t>::min();
      uint8_t maxTemp2 = std::numeric_limits<uint8_t>::min();
      uint8_t maxTemp3 = std::numeric_limits<uint8_t>::min();
#endif

      for (int windowRowsIndex = 0; windowRowsIndex < windowH; windowRowsIndex++) {
        for (int windowColsIndex = 0; windowColsIndex < windowW; windowColsIndex++) {
          if (((inputWidthIndex + windowColsIndex) < 0) || ((inputWidthIndex + windowColsIndex) >= inCols) ||
              ((inputHeightIndex + windowRowsIndex) < 0) || ((inputHeightIndex + windowRowsIndex) >= inRows)) {
#if defined(MS_USE_NEON)
            maxTemp = vmaxq_f32(maxTemp, vdupq_n_f32(minAsQuantized));
#else
            maxTemp0 = std::max(minAsQuantized, maxTemp0);
            maxTemp1 = std::max(minAsQuantized, maxTemp1);
            maxTemp2 = std::max(minAsQuantized, maxTemp2);
            maxTemp3 = std::max(minAsQuantized, maxTemp3);
#endif
          } else {
            auto offSet = inRows * inCols * channelIndex * 4 +
                          ((inputHeightIndex + windowRowsIndex) * inCols + inputWidthIndex + windowColsIndex) * 4;
#if defined(MS_USE_NEON)
            tmp[0] = inputBatchPtr[offSet + 0];
            tmp[1] = inputBatchPtr[offSet + 1];
            tmp[2] = inputBatchPtr[offSet + 2];
            tmp[3] = inputBatchPtr[offSet + 3];
            maxTemp = vmaxq_f32(maxTemp, vld1q_f32(tmp));
#else
            maxTemp0 = std::max(inputBatchPtr[offSet + 0], maxTemp0);
            maxTemp1 = std::max(inputBatchPtr[offSet + 1], maxTemp1);
            maxTemp2 = std::max(inputBatchPtr[offSet + 2], maxTemp2);
            maxTemp3 = std::max(inputBatchPtr[offSet + 3], maxTemp3);
#endif
          }
        }
      }
#if defined(MS_USE_NEON)
#if defined(ARM64)
      auto fv = vfmaq_f32(ozp, vsubq_f32(maxTemp, inzp), tscale);
      auto output = vreinterpretq_u8_s32(vcvtaq_s32_f32(fv));
      outputTemp[0] = vgetq_lane_u8(output, 0);
      outputTemp[1] = vgetq_lane_u8(output, 4);
      outputTemp[2] = vgetq_lane_u8(output, 8);
      outputTemp[3] = vgetq_lane_u8(output, 12);
#else
      auto fv = vsubq_f32(maxTemp, inzp);
      float32x4_t tmpMul = ozp;
      asm volatile("vmla.f32 %q0, %q2, %q3"
                   : "=w"(tmpMul)  // %0
                   : "0"(tmpMul),
                     "w"(fv),     // %2
                     "w"(tscale)  // %3
                   :);
      int32x4_t tmpInt32;
      asm volatile("VCVT.S32.F32 %q0, %q1" : "=w"(tmpInt32) : "w"(tmpMul) :);
      auto output = vreinterpretq_u8_s32(tmpInt32);
      outputTemp[0] = vgetq_lane_u8(output, 0);
      outputTemp[1] = vgetq_lane_u8(output, 4);
      outputTemp[2] = vgetq_lane_u8(output, 8);
      outputTemp[3] = vgetq_lane_u8(output, 12);
#endif
#else
      outputTemp[0] = uint8_t(std::round((maxTemp0 - inputZeroPoint) * transScale + outputZeroPoint));
      outputTemp[1] = uint8_t(std::round((maxTemp1 - inputZeroPoint) * transScale + outputZeroPoint));
      outputTemp[2] = uint8_t(std::round((maxTemp2 - inputZeroPoint) * transScale + outputZeroPoint));
      outputTemp[3] = uint8_t(std::round((maxTemp3 - inputZeroPoint) * transScale + outputZeroPoint));
#endif
    }
  }

  return RET_OK;
}

int MaxPoolingUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                             const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto status = PreExecute(inputs, outputs);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }
  auto input = inputs[0];
  auto output = outputs[0];

  MS_ASSERT(input->GetNDim() == 4);

  const int64_t inBatch = input->Batch();
  const int64_t inChannel = input->Channel();
  inRows = input->Height();
  inCols = input->Width();
  inputC4 = UP_DIV(inChannel, 4);

  padRows = padUp;
  padCols = padLeft;
  const int64_t windowRows = windowH;
  const int64_t windowCols = windowW;
  const int64_t rowStride = strideH;
  const int64_t colStride = strideW;

  outHeight = output->Height();
  outWidth = output->Width();
  outputPlane = outHeight * outWidth;

  switch (padMode) {
    case PadMode_VALID:
      padRows = padCols = 0;
      break;
    case PadMode_SAME: {
      auto widthNeeded = (outWidth - 1) * colStride + windowCols - inCols;
      auto heightNeeded = (outHeight - 1) * rowStride + windowRows - inRows;
      padLeft = widthNeeded > 0 ? widthNeeded / 2 : 0;
      padRight = padLeft;
      padUp = heightNeeded > 0 ? heightNeeded / 2 : 0;
      padDown = padUp;
      break;
    }
    case PadMode_CAFFE:
      break;
    default:
      MS_LOGE("Unsupported PadMode: %d", padMode);
      return RET_ERROR;
  }

  uint8_t *inputPtr = (uint8_t *)input->GetData();
  uint8_t *outputPtr = (uint8_t *)output->GetData();

  transScale = inputScale / outputScale;
  countUnit = UP_DIV(outHeight * outWidth, threadCount);

  for (int batchIndex = 0; batchIndex < inBatch; batchIndex++) {
    outputBatchPtr = outputPtr + batchIndex * outWidth * outHeight * inputC4 * 4;
    inputBatchPtr = inputPtr + batchIndex * inCols * inRows * inputC4 * 4;

    auto ret = LiteBackendParallelLaunch(MaxPoolingUint8Run, this, threadCount);
    if (ret != RET_OK) {
      return ret;
    }
  }
  return PostExecute(inputs, outputs, Format_NC4HW4);
}
}  // namespace predict_c
}  // namespace mindspore