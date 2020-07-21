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

#include "add_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
AddUint8::AddUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                   const Vector<mindspore::predict_c::Tensor *> &outputs, const mindspore::predict_c::OpDef &opDef,
                   const mindspore::predict_c::InnerContext *ctx, const mindspore::predict_c::OpDesc &desc)
    : OpAdd<uint8_t>(inputs, outputs, opDef, ctx, desc) {
  threadCount = ctx->threadNum;
}
int AddUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                   const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 2);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 3);
  MS_ASSERT(quantArgs.at(0) != nullptr);
  input1Scale = quantArgs.at(0)->scale;
  input1Offset = quantArgs.at(0)->zeroPoint * -1;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  input2Scale = quantArgs.at(1)->scale;
  input2Offset = quantArgs.at(1)->zeroPoint * -1;
  MS_ASSERT(quantArgs.at(2) != nullptr);
  outputScale = quantArgs.at(2)->scale;
  outputOffset = quantArgs.at(2)->zeroPoint;

  const int leftShift = 20;
  const double twiceMaxInputScale = 2 * std::max(input1Scale, input2Scale);
  const double realInput1Multiplier = input1Scale / twiceMaxInputScale;
  const double realInput2Multiplier = input2Scale / twiceMaxInputScale;
  const double realOutputMultiplier = twiceMaxInputScale / ((1 << leftShift) * outputScale);

  QuantizeMultiplierSmallerThanOne(realInput1Multiplier, &input1Multiplier, &input1Shift);
  QuantizeMultiplierSmallerThanOne(realInput2Multiplier, &input2Multiplier, &input2Shift);
  QuantizeMultiplierSmallerThanOne(realOutputMultiplier, &outputMultiplier, &outputShift);

  CalculateActivationRangeUint8(ActivationType_NO_ACTIVATION, outputOffset, outputScale, &outputActivationMin,
                                &outputActivationMax);

  int kReverseShiftResult1 = -input1Shift;
  int kReverseShiftResult2 = -input2Shift;

  int leftShift1 = kReverseShiftResult1 > 0 ? kReverseShiftResult1 : 0;
  rightShift1 = kReverseShiftResult1 > 0 ? 0 : -kReverseShiftResult1;

  int leftShift2 = kReverseShiftResult2 > 0 ? kReverseShiftResult2 : 0;
  rightShift2 = kReverseShiftResult2 > 0 ? 0 : -kReverseShiftResult2;

  leftShiftOut = -outputShift > 0 ? -outputShift : 0;
  rightShiftOut = -outputShift > 0 ? 0 : outputShift;

  leftShiftResult1 = (1 << leftShift) * ((1 << leftShift1));
  leftShiftResult2 = (1 << leftShift) * ((1 << leftShift2));

  const int left1 = leftShift + leftShift1;
  const int left2 = leftShift + leftShift2;

  MS_ASSERT(left1 == leftShift);
  MS_ASSERT(left2 == leftShift);

  return RET_OK;
}

int AddUint8::DoExecute(int tId) {
  int64_t realDstCount = MSMIN(size - tId * countUnit, countUnit);
  uint8_t *curInput1Data = input1Data + tId * countUnit;
  uint8_t *curInput2Data = input2Data + tId * countUnit;
  uint8_t *curOutputData = outputData + tId * countUnit;

  int i = 0;

#ifdef MS_USE_NEON
  int16x8_t input1OffsetVec = vdupq_n_s16(input1Offset);
  int16x8_t input2OffsetVec = vdupq_n_s16(input2Offset);
  int32x4_t outputOffsetVec = vdupq_n_s32(outputOffset);
  int32x4_t outputActivationMinVec = vdupq_n_s32(outputActivationMin);
  int32x4_t outputActivationMaxVec = vdupq_n_s32(outputActivationMax);
  int32x4_t leftShiftResult1Vec = vdupq_n_s32(leftShiftResult1);
  int32x4_t leftShiftResult2Vec = vdupq_n_s32(leftShiftResult2);
  int32x4_t input1MultiplierVec = vdupq_n_s32(input1Multiplier);
  int32x4_t input2MultiplierVec = vdupq_n_s32(input2Multiplier);
  int32x4_t outputMultiplierVec = vdupq_n_s32(outputMultiplier);
  int32x4_t leftShiftOutVec = vdupq_n_s32((1 << leftShiftOut));
  int32x4_t rightShift1Vec = vdupq_n_s32(-rightShift1);
  int32x4_t rightShift2Vec = vdupq_n_s32(-rightShift2);

  for (; i <= realDstCount - 8; i += 8) {
    uint8x8_t input1Uint8 = vld1_u8(curInput1Data);
    int16x8_t input1S16 = vreinterpretq_s16_u16(vmovl_u8(input1Uint8));
    int16x8_t input1Val = vaddq_s16(input1S16, input1OffsetVec);

    uint8x8_t input2Uint8 = vld1_u8(curInput2Data);
    int16x8_t input2S16 = vreinterpretq_s16_u16(vmovl_u8(input2Uint8));
    int16x8_t input2Val = vaddq_s16(input2S16, input2OffsetVec);

    int32x4_t input10 = vmovl_s16(vget_low_s16(input1Val));
    int32x4_t input11 = vmovl_s16(vget_high_s16(input1Val));

    int32x4_t input20 = vmovl_s16(vget_low_s16(input2Val));
    int32x4_t input21 = vmovl_s16(vget_high_s16(input2Val));

    int32x4_t shiftedInput1ValVec0 = vmulq_s32(input10, leftShiftResult1Vec);
    int32x4_t shiftedInput1ValVec1 = vmulq_s32(input11, leftShiftResult1Vec);

    int32x4_t shiftedInput2ValVec0 = vmulq_s32(input20, leftShiftResult2Vec);
    int32x4_t shiftedInput2ValVec1 = vmulq_s32(input21, leftShiftResult2Vec);

    shiftedInput1ValVec0 = vqrdmulhq_s32(shiftedInput1ValVec0, input1MultiplierVec);
    const int32x4_t fixup00 = vshrq_n_s32(vandq_s32(shiftedInput1ValVec0, rightShift1Vec), 31);
    const int32x4_t fixedUpX00 = vqaddq_s32(shiftedInput1ValVec0, fixup00);
    const int32x4_t scaledInput1ValVec0 = vrshlq_s32(fixedUpX00, rightShift1Vec);

    shiftedInput1ValVec1 = vqrdmulhq_s32(shiftedInput1ValVec1, input1MultiplierVec);
    const int32x4_t fixup01 = vshrq_n_s32(vandq_s32(shiftedInput1ValVec1, rightShift1Vec), 31);
    const int32x4_t fixedUpX01 = vqaddq_s32(shiftedInput1ValVec1, fixup01);
    const int32x4_t scaledInput1ValVec1 = vrshlq_s32(fixedUpX01, rightShift1Vec);

    shiftedInput2ValVec0 = vqrdmulhq_s32(shiftedInput2ValVec0, input2MultiplierVec);
    const int32x4_t fixup20 = vshrq_n_s32(vandq_s32(shiftedInput2ValVec0, rightShift2Vec), 31);
    const int32x4_t fixedUpX20 = vqaddq_s32(shiftedInput2ValVec0, fixup20);
    const int32x4_t scaledInput2ValVec0 = vrshlq_s32(fixedUpX20, rightShift2Vec);

    shiftedInput2ValVec1 = vqrdmulhq_s32(shiftedInput2ValVec1, input2MultiplierVec);
    const int32x4_t fixup21 = vshrq_n_s32(vandq_s32(shiftedInput2ValVec1, rightShift2Vec), 31);
    const int32x4_t fixedUpX21 = vqaddq_s32(shiftedInput2ValVec1, fixup21);
    const int32x4_t scaledInput2ValVec1 = vrshlq_s32(fixedUpX21, rightShift2Vec);

    int32x4_t rawSum0 = vaddq_s32(scaledInput1ValVec0, scaledInput2ValVec0);
    int32x4_t rawSum1 = vaddq_s32(scaledInput1ValVec1, scaledInput2ValVec1);

    rawSum0 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(vmulq_s32(rawSum0, leftShiftOutVec), outputMultiplierVec), rightShiftOut);

    rawSum1 = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(vmulq_s32(rawSum1, leftShiftOutVec), outputMultiplierVec), rightShiftOut);

    rawSum0 = vaddq_s32(rawSum0, outputOffsetVec);
    rawSum1 = vaddq_s32(rawSum1, outputOffsetVec);

    rawSum0 = vmaxq_s32(rawSum0, outputActivationMinVec);
    rawSum1 = vmaxq_s32(rawSum1, outputActivationMinVec);

    rawSum0 = vminq_s32(rawSum0, outputActivationMaxVec);
    rawSum1 = vminq_s32(rawSum1, outputActivationMaxVec);

    int16x4_t rawSumS16n0 = vqmovn_s32(rawSum0);
    int16x4_t rawSumS16n1 = vqmovn_s32(rawSum1);

    int16x8_t resS16 = vcombine_s16(rawSumS16n0, rawSumS16n1);

    uint8x8_t resU8n0 = vqmovun_s16(resS16);

    vst1_u8(curOutputData, resU8n0);

    curInput1Data += 8;
    curInput2Data += 8;
    curOutputData += 8;
  }
  return RET_OK;
#endif
  for (; i < realDstCount; i++) {
    const int32_t input1Val = input1Offset + curInput1Data[i];
    const int32_t input2Val = input2Offset + curInput2Data[i];
    const int32_t shiftedInput1Val = input1Val * leftShiftResult1;
    const int32_t shiftedInput2Val = input2Val * leftShiftResult2;
    const int32_t scaledInput1Val =
      RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(shiftedInput1Val, input1Multiplier), rightShift1);
    const int32_t scaledInput2Val =
      RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(shiftedInput2Val, input2Multiplier), rightShift2);
    const int32_t rawSum = scaledInput1Val + scaledInput2Val;
    const int32_t rawOutput =
      RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(rawSum * (1 << leftShiftOut), outputMultiplier),
                          rightShiftOut) +
      outputOffset;
    const int32_t clampedOutput = std::min(outputActivationMax, std::max(outputActivationMin, rawOutput));
    curOutputData[i] = static_cast<uint8_t>(clampedOutput);
  }

  return RET_OK;
}

int AddUint8Run(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto add = (AddUint8 *)cdata;
  add->DoExecute(task_id);
  return RET_OK;
}

int AddUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                      const Vector<mindspore::predict_c::Tensor *> &outputs) {
  input1Data = (uint8_t *)inputs[0]->GetData();
  input2Data = (uint8_t *)inputs[1]->GetData();
  outputData = (uint8_t *)outputs[0]->GetData();

  outputChannels = inputs[0]->Channel();
  size = inputs[0]->Batch() * inputs[0]->Height() * inputs[0]->Width() * ROUND_UP(outputChannels, 4);
  int threadNumber = std::max(threadCount, 1);
  countUnit = UP_DIV(size, threadNumber);

  if (broadcasting) {
    input1Data = new (std::nothrow) uint8_t[outputs[0]->GetElementSize()];
    input2Data = new (std::nothrow) uint8_t[outputs[0]->GetElementSize()];

    auto status = TileDimensions(input1Data, input2Data, *inputs[0], *inputs[1]);
    if (status != RET_OK) {
      MS_LOGE("Tile add_uint8 input tensors faild: %d", status);
      return RET_ERROR;
    }
    status = LiteBackendParallelLaunch(AddUint8Run, this, threadCount);
    delete[] input1Data;
    delete[] input2Data;
    return status;
  }

  auto ret = LiteBackendParallelLaunch(AddUint8Run, this, threadCount);

  return ret;
}
}  // namespace predict_c
}  // namespace mindspore
