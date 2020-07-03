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

#include "concat_uint8.h"
#include "csrc/runtime/runtime_api.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "common/op_func_comm.h"

namespace mindspore {
namespace predict_c {
ConcatUint8::ConcatUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs,
                         const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                         const mindspore::predict_c::OpDesc &desc)
    : OpConcat(inputs, outputs, opDef, ctx, desc) {
  thread_count_ = ctx->threadNum;
}

int ConcatUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                      const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == inputs.size() + outputs.size());

  auto inputLen = inputs.size();
  for (int i = 0; i < inputLen; i++) {
    MS_ASSERT(quantArgs.at(i) != nullptr);
    inputScale.push_back(quantArgs.at(i)->scale);
    inputZeroPoint.push_back(quantArgs.at(i)->zeroPoint);
  }
  MS_ASSERT(quantArgs.at(inputLen) != nullptr);
  outputScale = quantArgs.at(inputLen)->scale;
  outputZeroPoint = quantArgs.at(inputLen)->zeroPoint;
  inverseOutputScale = 1.f / outputScale;
  return RET_OK;
}

void ConcatUint8::CopyUnit(size_t inputIndex, uint8_t *inputPtr, uint8_t *outputPtr, size_t copySize) {
  if (inputZeroPoint[inputIndex] == outputZeroPoint && inputScale[inputIndex] == outputScale) {
    (void)memcpy(outputPtr, inputPtr, copySize * sizeof(uint8_t));
  } else {
    const float scale = inputScale[inputIndex] * inverseOutputScale;
    const float bias = -inputZeroPoint[inputIndex] * scale;
    size_t cc = copySize - copySize % 16;

#if defined(MS_USE_NEON)
    int32_t x = 0;
    int32_t y = 255;
    int32x4_t vx = vdupq_n_s32(x);
    int32x4_t vy = vdupq_n_s32(y);
    int32x4_t zp = vdupq_n_s32(outputZeroPoint);
    float32x4_t vscale = vdupq_n_f32(scale);

#ifdef ARM64
    float32x4_t vbias = vdupq_n_f32(bias);
#else
    float32x4_t vbias = vaddq_f32(vdupq_n_f32(bias), vdupq_n_f32(0.5f));  // bias + round
#endif

    uint8_t *val = inputPtr;
    uint8_t *output = outputPtr;
    for (int j = 0; j < cc; j += 16, val += 16) {
      uint8x16_t vin = vld1q_u8(val);
      uint16x8_t h0 = vmovl_u8(vget_low_u8(vin));
      uint16x8_t h1 = vmovl_u8(vget_high_u8(vin));
      uint32x4_t s0 = vmovl_u16(vget_low_u16(h0));
      uint32x4_t s1 = vmovl_u16(vget_high_u16(h0));
      uint32x4_t s2 = vmovl_u16(vget_low_u16(h1));
      uint32x4_t s3 = vmovl_u16(vget_high_u16(h1));
      float32x4_t f0 = vcvtq_f32_u32(s0);
      float32x4_t f1 = vcvtq_f32_u32(s1);
      float32x4_t f2 = vcvtq_f32_u32(s2);
      float32x4_t f3 = vcvtq_f32_u32(s3);

      f0 = vmlaq_f32(vbias, f0, vscale);
      f1 = vmlaq_f32(vbias, f1, vscale);
      f2 = vmlaq_f32(vbias, f2, vscale);
      f3 = vmlaq_f32(vbias, f3, vscale);

#ifdef ARM64
      int32x4_t y0 = vcvtaq_s32_f32(f0);
      int32x4_t y1 = vcvtaq_s32_f32(f1);
      int32x4_t y2 = vcvtaq_s32_f32(f2);
      int32x4_t y3 = vcvtaq_s32_f32(f3);
#else
      int32x4_t y0 = vcvtq_s32_f32(f0);
      int32x4_t y1 = vcvtq_s32_f32(f1);
      int32x4_t y2 = vcvtq_s32_f32(f2);
      int32x4_t y3 = vcvtq_s32_f32(f3);
#endif

      y0 = vaddq_s32(y0, zp);
      y0 = vmaxq_s32(y0, vx);
      y0 = vminq_s32(y0, vy);

      y1 = vaddq_s32(y1, zp);
      y1 = vmaxq_s32(y1, vx);
      y1 = vminq_s32(y1, vy);

      y2 = vaddq_s32(y2, zp);
      y2 = vmaxq_s32(y2, vx);
      y2 = vminq_s32(y2, vy);

      y3 = vaddq_s32(y3, zp);
      y3 = vmaxq_s32(y3, vx);
      y3 = vminq_s32(y3, vy);

      uint8x16_t z0 = vreinterpretq_u8_s32(y0);
      uint8x16_t z1 = vreinterpretq_u8_s32(y1);
      uint8x16_t z2 = vreinterpretq_u8_s32(y2);
      uint8x16_t z3 = vreinterpretq_u8_s32(y3);

#ifdef ARM64
      z0 = vuzp1q_u8(z0, z1);
      z2 = vuzp1q_u8(z2, z3);
      z0 = vuzp1q_u8(z0, z2);
#else
      uint8x16x2_t uz0 = vuzpq_u8(z0, z1);
      uint8x16x2_t uz1 = vuzpq_u8(z2, z3);
      uint8x16x2_t uz2 = vuzpq_u8(uz0.val[0], uz1.val[0]);
      z0 = uz2.val[0];
#endif
      vst1q_u8(output, z0);

      output += 16;
    }

#else
    for (int j = 0; j < cc; j++) {
      const int32_t value = static_cast<int32_t>(round(inputPtr[j] * scale + bias)) + outputZeroPoint;
      outputPtr[j] = static_cast<uint8_t>(std::max(std::min(255, value), 0));
    }
#endif

    for (int j = cc; j < copySize; j++) {
      const int32_t value = static_cast<int32_t>(round(inputPtr[j] * scale + bias)) + outputZeroPoint;
      outputPtr[j] = static_cast<uint8_t>(std::max(std::min(255, value), 0));
    }
  }
}

int ConcatUint8::ConcatBatch(const Vector<Tensor *> &inputs, Tensor *output) {
  auto outputPtr = (uint8_t *)output->GetData();
  for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
    auto input = inputs.at(inputIndex);
    auto inputPtr = (uint8_t *)input->GetData();
    CopyUnit(inputIndex, inputPtr, outputPtr, input->GetElementSize());
    outputPtr += input->GetElementSize();
  }
  return RET_OK;
}

void ConcatUint8::DoConcatChannel(int task_id) {
  for (int bb = 0; bb < out_batch_; bb++) {
    int curCIndex = 0;
    for (size_t inputIndex = 0; inputIndex < inputs_.size(); inputIndex++) {
      auto input = inputs_[inputIndex];
      int icc4 = UP_DIV(input->Channel(), 4) * 4;
      auto inputPtr = (uint8_t *)input->GetData() + bb * input->GetElementSize() / out_batch_;
      auto dstPtr = (uint8_t *)output_->GetData() + out_size_ * curCIndex + bb * output_->GetElementSize() / out_batch_;
      CopyUnit(inputIndex, inputPtr, dstPtr, out_size_ * icc4);
      curCIndex += icc4;
    }
  }
}

int ConcatChannelRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto concat_op = (ConcatUint8 *)cdata;
  concat_op->DoConcatChannel(task_id);
  return RET_OK;
}

int ConcatUint8::ConcatChannel(const Vector<Tensor *> &inputs, Tensor *output) {
  out_size_ = output_->Width() * output_->Height();
  out_batch_ = output_->Batch();

  bool NchwFormatTran = false;
  for (int i = 0; i < inputs.size(); i++) {
    if (inputs[i]->Channel() % 4 != 0) {
      NchwFormatTran = true;
    }
  }
  Vector<int64_t> tmpDims = output->GetDims();

  if (NchwFormatTran) {
    Unique_ptr<Tensor> tmpOutput(new Tensor(DataType_DT_UINT8, tmpDims, Format_NCHW, nullptr));
    tmpOutput->MallocData();
    auto tmpOutPtr = (uint8_t *)tmpOutput->GetData();
    for (int batchIndex = 0; batchIndex < output->Batch(); batchIndex++) {
      auto curTmpPtr = tmpOutPtr;
      for (int inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
        auto input = inputs[inputIndex];

        int size = input->Width() * input->Height() * input->Channel();
        MSUnpackC4Uint8(curTmpPtr, (uint8_t *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch(),
                        input->Width() * input->Height(), input->Channel());
        CopyUnit(inputIndex, curTmpPtr, curTmpPtr, size * sizeof(uint8_t));
        curTmpPtr += size;
      }
      MSPackC4Uint8((uint8_t *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch(), tmpOutPtr,
                    output->Width() * output->Height(), output->Channel());
    }
    return RET_OK;
  }

  auto ret = LiteBackendParallelLaunch(ConcatChannelRun, this, thread_count_);
  if (ret != RET_OK) {
    return ret;
  }

  return RET_OK;
}

int ConcatUint8::ConcatHeight(const Vector<Tensor *> &inputs, Tensor *output) {
  const int occ4 = UP_DIV(output->Channel(), 4);
  const int height = output->Height();
  const int width = output->Width();
  const int outputPlaneStride = 4 * height * width;
  const int outputLineStride = 4 * width;

  for (int batchIndex = 0; batchIndex < output->Batch(); ++batchIndex) {
    auto outputPtr = (uint8_t *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();
    int currentPositionH = 0;
    for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
      auto input = inputs[inputIndex];
      auto inputPtr = (uint8_t *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
      int inputH = input->Height();
      int inputPlaneStride = input->Width() * input->Height() * 4;
      for (int z = 0; z < occ4; ++z) {
        auto dstZ = outputPtr + outputPlaneStride * z;
        auto srcZ = inputPtr + inputPlaneStride * z;
        CopyUnit(inputIndex, srcZ, dstZ + currentPositionH * outputLineStride, inputPlaneStride);
      }
      currentPositionH += inputH;
    }
  }
  return RET_OK;
}

int ConcatUint8::ConcatWidth(const Vector<Tensor *> &inputs, Tensor *output) {
  const int occ4 = UP_DIV(output->Channel(), 4);
  const int height = output->Height();
  const int width = output->Width();
  const int outputPlaneStride = 4 * height * width;
  const int outputLineStride = 4 * width;

  for (int batchIndex = 0; batchIndex < output->Batch(); ++batchIndex) {
    int currentPositionW = 0;
    auto outputPtr = (uint8_t *)output->GetData() + batchIndex * output->GetElementSize() / output->Batch();

    for (size_t inputIndex = 0; inputIndex < inputs.size(); inputIndex++) {
      auto input = inputs[inputIndex];
      auto inputPtr = (uint8_t *)input->GetData() + batchIndex * input->GetElementSize() / input->Batch();
      int inputPlaneStride = input->Height() * input->Width() * 4;
      int inputW = input->Width();
      int inputLineStride = inputW * 4;
      for (int z = 0; z < occ4; ++z) {
        uint8_t *dstZ = outputPtr + outputPlaneStride * z;
        uint8_t *srcZ = inputPtr + inputPlaneStride * z;
        for (int y = 0; y < height; ++y) {
          uint8_t *dstY = dstZ + outputLineStride * y + currentPositionW * 4;
          uint8_t *srcY = srcZ + inputLineStride * y;
          CopyUnit(inputIndex, srcY, dstY, 4 * inputW);
        }
      }
      currentPositionW += inputW;
    }
  }
  return RET_OK;
}

void ConcatUint8::PreCheck(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  int inputsCount = (int)inputs.size();
  MS_ASSERT(inputsCount > 1);
  int concatSize = 0;

  auto outputDims = outputs[0]->GetDims();
  auto inputNdim = inputs.front()->GetNDim();
  for (int i = 0; i < inputsCount; i++) {
    auto inputDims = inputs[i]->GetDims();
    MS_ASSERT(inputDims.size() == inputNdim);
    for (int j = 0; j < inputNdim; j++) {
      if (j != real_axis_) {
        MS_ASSERT(inputDims[j] == outputDims[j]);
      }
    }
    concatSize += inputDims[real_axis_];
  }
  MS_ASSERT(concatSize == outputDims[real_axis_]);
  auto inputFormat = inputs.at(0)->GetFormat();
  auto inputDataType = inputs.at(0)->GetDataType();
  for (int i = 0; i < inputsCount; i++) {
    MS_ASSERT(inputs.at(i)->GetFormat() == inputFormat);
    MS_ASSERT(inputs.at(i)->GetDataType() == inputDataType);
  }
}

int ConcatUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                         const Vector<mindspore::predict_c::Tensor *> &outputs) {
  MS_ASSERT(inputs.size() >= 1);
  auto curFormat = inputs.front()->GetFormat();
  auto status = PreExecute(inputs, outputs, curFormat);
  if (status != RET_OK) {
    MS_LOGE("PreExecute failed: %d", status);
    return status;
  }
  PreCheck(inputs, outputs);

  inputs_ = inputs;
  output_ = outputs.at(0);

  if (inputs.at(0)->GetFormat() == Format_NC4HW4) {
    switch (real_axis_) {
      case 0:
        ConcatBatch(inputs, output_);
        break;
      case 1:
        ConcatChannel(inputs, output_);
        break;
      case 2:
        ConcatHeight(inputs, output_);
        break;
      case 3:
        ConcatWidth(inputs, output_);
        break;
      default:
        break;
    }
  } else {
    int inputsCount = (int)inputs.size();
    auto outputDims = outputs[0]->GetDims();

    int outerSize = 1;
    for (int i = real_axis_ - 1; i >= 0; i--) {
      outerSize *= outputDims[i];
    }

    auto *outputPtr = static_cast<uint8_t *>(outputs[0]->GetData());
    for (int k = 0; k < outerSize; k++) {
      for (int i = 0; i < inputsCount; ++i) {
        auto inputDims = inputs[i]->GetDims();
        const int copySize = inputDims[real_axis_] * inputs[i]->Stride(real_axis_);
        const uint8_t *inputPtr = static_cast<uint8_t *>(inputs[i]->GetData()) + k * copySize;
        if (inputZeroPoint[i] == outputZeroPoint && inputScale[i] == outputScale) {
          (void)memcpy(outputPtr, inputPtr, copySize);
        } else {
          const float scale = inputScale[i] * inverseOutputScale;
          const float bias = -inputZeroPoint[i] * scale;
          for (int j = 0; j < copySize; ++j) {
            const int32_t value = static_cast<int32_t>(round(inputPtr[j] * scale + bias)) + outputZeroPoint;
            outputPtr[j] = static_cast<uint8_t>(std::max(std::min(255, value), 0));
          }
        }
        outputPtr += copySize;
      }
    }
  }  // NCHW/NHWC branch
  return PostExecute(inputs, outputs, curFormat);
}
}  // namespace predict_c
}  // namespace mindspore
