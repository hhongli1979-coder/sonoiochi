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

#include "pooling_fp32.h"
#include "csrc/runtime/runtime_api.h"

using namespace std;
namespace mindspore {
namespace predict_c {
PoolingFp32::PoolingFp32(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef &opDef,
                         const InnerContext *ctx, const OpDesc &desc)
    : OpPooling(inputs, outputs, opDef, ctx, desc) {
  threadCount = ctx->threadNum;
}

int PoolingFp32::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }
void PoolingFp32::DoPoolingAvg(const float *offsetInput, float *offsetOutput, int iw, int ih) {
#ifdef MS_USE_NEON
  float32x4_t sum = vdupq_n_f32(0);
#else
  float sum0 = 0;
  float sum1 = 0;
  float sum2 = 0;
  float sum3 = 0;
#endif

  const int khs = 0 < -ih ? -ih : 0;                                        // max
  const int khe = windowH < inputHeight - ih ? windowH : inputHeight - ih;  // min
  const int kws = 0 < -iw ? -iw : 0;                                        // max
  const int kwe = windowW < inputWidth - iw ? windowW : inputWidth - iw;    // min

  // sum
  int count = 0;
  if (padMode == PadMode_CAFFE) {
    count = (MSMIN(ih + windowH, inputHeight + padHeight) - ih) * (MSMIN(iw + windowW, inputWidth + padWidth) - iw);
  } else {
    count = (khe - khs) * (kwe - kws);
  }

  const float *kernelInput = offsetInput + khs * inputStep4;
  for (int kh = khs; kh < khe; kh++, kernelInput += inputStep4) {
    const float *cursorInput = kernelInput + kws * 4;
    for (int kw = kws; kw < kwe; kw++, cursorInput += 4) {
#ifdef MS_USE_NEON
      sum += vld1q_f32(cursorInput);
#else
      sum0 += cursorInput[0];
      sum1 += cursorInput[1];
      sum2 += cursorInput[2];
      sum3 += cursorInput[3];
#endif
    }
  }

  // avg
  if (count > 0) {
#ifdef MS_USE_NEON
    vst1q_f32(offsetOutput, sum / vdupq_n_f32(count));
#else
    offsetOutput[0] = sum0 / (float)count;
    offsetOutput[1] = sum1 / (float)count;
    offsetOutput[2] = sum2 / (float)count;
    offsetOutput[3] = sum3 / (float)count;
#endif
  } else {
#ifdef MS_USE_NEON
    vst1q_f32(offsetOutput, vdupq_n_f32(0));
#else
    offsetOutput[0] = 0;
    offsetOutput[1] = 0;
    offsetOutput[2] = 0;
    offsetOutput[3] = 0;
#endif
  }
}

int PoolingFp32::PoolingAvg(const float *channelInput, float *channelOutput) {
  {  // handle paddings
    const float *lineInput = channelInput - padHeight * inputStep4 - padWidth * 4;
    float *lineOutput = channelOutput;
    for (int oh = 0, ih = -padHeight; oh < inPadUp;
         oh++, ih += strideH, lineOutput += outputStep4, lineInput += strideInputStep4) {
      const float *offsetInput = lineInput;
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < outputWidth;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
        DoPoolingAvg(offsetInput, offsetOutput, iw, ih);
      }
    }
    for (int oh = inPadUp, ih = -padHeight + oh * strideH; oh < inPadDown;
         oh++, ih += strideH, lineOutput += outputStep4, lineInput += strideInputStep4) {
      const float *offsetInput = lineInput;
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < inPadLeft;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
        DoPoolingAvg(offsetInput, offsetOutput, iw, ih);
      }
      offsetInput = lineInput + inPadRight * strideW * 4;
      offsetOutput = lineOutput + inPadRight * 4;
      for (int ow = inPadRight, iw = -padWidth + ow * strideW; ow < outputWidth;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
        DoPoolingAvg(offsetInput, offsetOutput, iw, ih);
      }
    }
    for (int oh = inPadDown, ih = -padHeight + oh * strideH; oh < outputHeight;
         oh++, ih += strideH, lineOutput += outputStep4, lineInput += strideInputStep4) {
      const float *offsetInput = lineInput;
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < outputWidth;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
        DoPoolingAvg(offsetInput, offsetOutput, iw, ih);
      }
    }
  }

  {  // handle no paddings
    const float *lineInput =
      channelInput + (inPadUp * strideH - padHeight) * inputStep4 + (inPadLeft * strideW - padWidth) * 4;
    float *lineOutput = channelOutput + inPadUp * outputStep4 + inPadLeft * 4;

    for (int oh = inPadUp, ih = -padHeight + oh * strideH; oh < inPadDown;
         oh++, ih += strideH, lineOutput += outputStep4, lineInput += strideInputStep4) {
      const float *offsetInput = lineInput;
      float *offsetOutput = lineOutput;
      for (int ow = inPadLeft, iw = -padWidth + ow * strideW; ow < inPadRight;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
#ifdef MS_USE_NEON
        float32x4_t sum = vdupq_n_f32(0);
#else
        float sum0 = 0;
        float sum1 = 0;
        float sum2 = 0;
        float sum3 = 0;
#endif
        // sum
        int count = 0;
        const float *kernelInput = offsetInput;
        for (int kh = 0; kh < windowH; kh++, kernelInput += inputStep4) {
          const float *cursorInput = kernelInput;
          for (int kw = 0; kw < windowW; kw++, cursorInput += 4) {
#ifdef MS_USE_NEON
            sum += vld1q_f32(cursorInput);
#else
            sum0 += cursorInput[0];
            sum1 += cursorInput[1];
            sum2 += cursorInput[2];
            sum3 += cursorInput[3];
#endif
            count++;
          }
        }

        // avg
        if (count > 0) {
#ifdef MS_USE_NEON
          vst1q_f32(offsetOutput, sum / vdupq_n_f32(count));
#else
          offsetOutput[0] = sum0 / (float)count;
          offsetOutput[1] = sum1 / (float)count;
          offsetOutput[2] = sum2 / (float)count;
          offsetOutput[3] = sum3 / (float)count;
#endif
        } else {
#ifdef MS_USE_NEON
          vst1q_f32(offsetOutput, vdupq_n_f32(0));
#else
          offsetOutput[0] = 0;
          offsetOutput[1] = 0;
          offsetOutput[2] = 0;
          offsetOutput[3] = 0;
#endif
        }
      }
    }
  }

  return RET_OK;
}

void PoolingFp32::DoPoolingMax(const float *channelInput, float *offsetOutput, int iw, int ih) {
#ifdef MS_USE_NEON
  float32x4_t max = vdupq_n_f32(-FLT_MAX);
#else
  float max0 = -FLT_MAX;
  float max1 = -FLT_MAX;
  float max2 = -FLT_MAX;
  float max3 = -FLT_MAX;
#endif

  const float *bottomLine = channelInput + inputSize4 - inputStep4;
  for (int kh = 0; kh < windowH; kh++) {
    const int h = ih + kh;
    const float *paddedLineInput = nullptr;
    if (h < 0) {  // top replicate
      paddedLineInput = channelInput;
    } else if (h >= inputHeight) {  // bottom replicate
      paddedLineInput = bottomLine;
    } else {
      paddedLineInput = channelInput + h * inputStep4;
    }

    const float *rightEdge = paddedLineInput + inputStep4 - 4;
    for (int kw = 0; kw < windowW; kw++) {
      const int w = iw + kw;
      const float *cursorInput = nullptr;
      if (w < 0) {  // left replicate
        cursorInput = paddedLineInput;
      } else if (w >= inputWidth) {  // right replicate
        cursorInput = rightEdge;
      } else {
        cursorInput = paddedLineInput + 4 * w;
      }
#ifdef MS_USE_NEON
      max = vmaxq_f32(max, vld1q_f32(cursorInput));
#else
      max0 = std::max(max0, cursorInput[0]);
      max1 = std::max(max1, cursorInput[1]);
      max2 = std::max(max2, cursorInput[2]);
      max3 = std::max(max3, cursorInput[3]);
#endif
    }
  }

#ifdef MS_USE_NEON
  vst1q_f32(offsetOutput, max);
#else
  offsetOutput[0] = max0;
  offsetOutput[1] = max1;
  offsetOutput[2] = max2;
  offsetOutput[3] = max3;
#endif
}
int PoolingFp32::PoolingMax(const float *channelInput, float *channelOutput) {
  {  // handle paddings top
    float *lineOutput = channelOutput;
    for (int oh = 0, ih = -padHeight; oh < inPadUp; oh++, ih += strideH, lineOutput += outputStep4) {
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < outputWidth; ow++, iw += strideW, offsetOutput += 4) {
        DoPoolingMax(channelInput, offsetOutput, iw, ih);
      }
    }
    for (int oh = inPadUp, ih = -padHeight + oh * strideH; oh < inPadDown;
         oh++, ih += strideH, lineOutput += outputStep4) {
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < inPadLeft; ow++, iw += strideW, offsetOutput += 4) {
        DoPoolingMax(channelInput, offsetOutput, iw, ih);
      }
      offsetOutput = lineOutput + inPadRight * 4;
      for (int ow = inPadRight, iw = -padWidth + ow * strideW; ow < outputWidth;
           ow++, iw += strideW, offsetOutput += 4) {
        DoPoolingMax(channelInput, offsetOutput, iw, ih);
      }
    }
    for (int oh = inPadDown, ih = -padHeight + oh * strideH; oh < outputHeight;
         oh++, ih += strideH, lineOutput += outputStep4) {
      float *offsetOutput = lineOutput;
      for (int ow = 0, iw = -padWidth; ow < outputWidth; ow++, iw += strideW, offsetOutput += 4) {
        DoPoolingMax(channelInput, offsetOutput, iw, ih);
      }
    }
  }

  {  // handle no paddings
    const float *lineInput =
      channelInput + (inPadUp * strideH - padHeight) * inputStep4 + (inPadLeft * strideW - padWidth) * 4;
    float *lineOutput = channelOutput + inPadUp * outputStep4 + inPadLeft * 4;

    for (int oh = inPadUp, ih = -padHeight + oh * strideH; oh < inPadDown;
         oh++, ih += strideH, lineOutput += outputStep4, lineInput += strideInputStep4) {
      const float *offsetInput = lineInput;
      float *offsetOutput = lineOutput;
      for (int ow = inPadLeft, iw = -padWidth + ow * strideW; ow < inPadRight;
           ow++, iw += strideW, offsetOutput += 4, offsetInput += (strideW * 4)) {
#ifdef MS_USE_NEON
        float32x4_t max = vdupq_n_f32(-FLT_MAX);
#else
        float max0 = -FLT_MAX;
        float max1 = -FLT_MAX;
        float max2 = -FLT_MAX;
        float max3 = -FLT_MAX;
#endif
        const float *kernelInput = offsetInput;
        for (int kh = 0; kh < windowH; kh++, kernelInput += inputStep4) {
          const float *cursorInput = kernelInput;
          for (int kw = 0; kw < windowW; kw++, cursorInput += 4) {
#ifdef MS_USE_NEON
            max = vmaxq_f32(max, vld1q_f32(cursorInput));
#else
            max0 = std::max(max0, cursorInput[0]);
            max1 = std::max(max1, cursorInput[1]);
            max2 = std::max(max2, cursorInput[2]);
            max3 = std::max(max3, cursorInput[3]);
#endif
          }
        }

#ifdef MS_USE_NEON
        vst1q_f32(offsetOutput, max);
#else
        offsetOutput[0] = max0;
        offsetOutput[1] = max1;
        offsetOutput[2] = max2;
        offsetOutput[3] = max3;
#endif
      }
    }
  }

  return RET_OK;
}

void PoolingFp32::InitParam() {
  padHeight = padUp;
  padWidth = padLeft;

  inputWidth = input->Width();
  inputHeight = input->Height();
  outputWidth = output->Width();
  outputHeight = output->Height();

  inputStep4 = 4 * inputWidth;
  inputSize4 = 4 * inputWidth * inputHeight;
  strideInputStep4 = 4 * inputWidth * strideH;
  outputStep4 = 4 * outputWidth;
  outputSize4 = 4 * outputWidth * outputHeight;

  if (global) {
    padWidth = padHeight = 0;
  }
  if (padMode == PadMode_SAME) {
    int padNeededWidth = (outputWidth - 1) * strideW + windowW - inputWidth;
    int padNeededHeight = (outputHeight - 1) * strideH + windowH - inputHeight;
    padWidth = padNeededWidth > 0 ? padNeededWidth / 2 : 0;
    padHeight = padNeededHeight > 0 ? padNeededHeight / 2 : 0;
  } else if (padMode == PadMode_VALID) {
    padWidth = padHeight = 0;
  }

  inPadUp = padHeight <= 0 ? 0 : (padHeight + strideH - 1) / strideH;
  inPadDown = (padHeight + inputHeight - windowH) / strideH + 1;
  inPadLeft = padWidth <= 0 ? 0 : (padWidth + strideW - 1) / strideW;
  inPadRight = (padWidth + inputWidth - windowH) / strideW + 1;
}

int PoolingFp32::DoExecute(const int tId) {
  auto srcPtr = (float *)input->GetData();
  auto dstPtr = (float *)output->GetData();

  auto totalDepth = input->Batch() * UP_DIV(input->Channel(), 4);
  for (int channel = tId; channel < totalDepth; channel += threadCount) {
    if (poolingMode == PoolMode_MEAN_POOLING) {
      PoolingAvg(srcPtr + channel * inputSize4, dstPtr + outputSize4 * channel);
    } else if (poolingMode == PoolMode_MAX_POOLING) {
      PoolingMax(srcPtr + channel * inputSize4, dstPtr + outputSize4 * channel);
    } else {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int PoolingRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto pooling = (PoolingFp32 *)cdata;
  pooling->DoExecute(task_id);
  return RET_OK;
}

int PoolingFp32::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  PreExecute(inputs, outputs);

  input = inputs[0];
  output = outputs[0];
  InitParam();

  auto ret = LiteBackendParallelLaunch(PoolingRun, this, threadCount);
  if (ret != RET_OK) {
    return ret;
  }

  PostExecute(inputs, outputs);
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
