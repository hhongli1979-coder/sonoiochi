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

#define __STDC_FORMAT_MACROS
#include <inttypes.h>
#undef __STDC_FORMAT_MACROS
#include "csrc/operator/cpu/common/op_func_comm.h"
#include "cinclude/errorcode.h"
#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include "common_c/common.h"

namespace mindspore {
namespace predict_c {
#ifndef MS_USE_NEON
#ifndef MS_USE_SSE

void MSAddBias(float* srcPtr, const float* bias, size_t unitSize, size_t count) {
  if (srcPtr == nullptr || bias == nullptr) {
    return;
  }
  for (size_t stepU = 0; stepU < count; stepU++) {
    float* tmpPtr = srcPtr + unitSize * CAL_STEP * stepU;
    const float* biasPtr = bias + CAL_STEP * stepU;
    for (size_t step = 0; step < unitSize; step++) {
      float* dstPtr = tmpPtr + CAL_STEP * step;
      for (int i = 0; i < CAL_STEP; i++) {
        dstPtr[i] += biasPtr[i];
      }
    }
  }
}

void MSAddBiasRelu(float* srcPtr, const float* bias, size_t unitSize, size_t count) {
  if (srcPtr == nullptr || bias == nullptr) {
    return;
  }
  for (size_t stepU = 0; stepU < count; stepU++) {
    float* tmpPtr = srcPtr + unitSize * CAL_STEP * stepU;
    const float* biasPtr = bias + CAL_STEP * stepU;
    for (size_t step = 0; step < unitSize; step++) {
      float* dstPtr = tmpPtr + CAL_STEP * step;
      for (int i = 0; i < CAL_STEP; i++) {
        dstPtr[i] += biasPtr[i];
        dstPtr[i] = (dstPtr[i] < 0) ? 0 : dstPtr[i];
      }
    }
  }
}

void MSAddBiasRelu6(float* srcPtr, const float* bias, size_t unitSize, size_t count) {
  if (srcPtr == nullptr || bias == nullptr) {
    return;
  }
  for (size_t stepU = 0; stepU < count; stepU++) {
    float* tmpPtr = srcPtr + unitSize * CAL_STEP * stepU;
    const float* biasPtr = bias + CAL_STEP * stepU;
    for (size_t step = 0; step < unitSize; step++) {
      float* dstPtr = tmpPtr + CAL_STEP * step;
      for (int i = 0; i < CAL_STEP; i++) {
        dstPtr[i] += biasPtr[i];
        dstPtr[i] = (dstPtr[i] < 0) ? 0 : dstPtr[i];
        dstPtr[i] = (dstPtr[i] > 6.0f) ? 6.0f : dstPtr[i];
      }
    }
  }
}

void MSCopyC4WithStride(const float* srcPtr, float* dstPtr, size_t srcStride, size_t dstStride, size_t count) {
  if (srcPtr == nullptr || dstPtr == nullptr) {
    return;
  }
  for (size_t stepU = 0; stepU < count; stepU++) {
    auto sPtr = srcPtr + stepU * srcStride;
    auto dPtr = dstPtr + stepU * dstStride;
    int tmpC = 0;
    while (tmpC < CAL_STEP) {
      dPtr[tmpC] = sPtr[tmpC];
      tmpC++;
    }
  }
}
#endif

void MSExpC8(float* dest, const float* source, const float* parameters, size_t countC8) {
  auto count = countC8 * 8;
  auto param = parameters[0];
  float xLimit = 87;
  for (int i = 0; i < count; ++i) {
    auto x = -source[i];
    x = MSMAX(x, -xLimit);
    x = MSMIN(x, xLimit);
    int div = (x * parameters[1]);
    int div2 = (div + 127) << 23;
    auto xReamin = x - div * param;
    float expBasic = *(float*)(&div2);
    auto t = xReamin;
    auto expRemain =
      ((((parameters[7] * t + parameters[6]) * t + parameters[5]) * t + parameters[4]) * t + parameters[3]) * t +
      parameters[2];
    dest[i] = expBasic * expRemain;
  }
}

void MSPackC4(float* dstPtr, const float* srcPtr, size_t area, size_t depth) {
  MS_ASSERT(dstPtr != nullptr);
  MS_ASSERT(srcPtr != nullptr);
  int cur = 0;
  size_t size = area * UP_DIV(depth, CAL_STEP) * CAL_STEP * sizeof(float);
  (void)memset(dstPtr, 0, size);
  for (size_t step = 0; step < depth; step++) {
    auto plane = step / CAL_STEP;
    auto offset = step % CAL_STEP;
    auto dstPlane = plane * area * CAL_STEP + dstPtr;
    for (size_t i = 0; i < area; i++) {
      dstPlane[CAL_STEP * i + offset] = srcPtr[cur++];
    }
  }
}

void MSUnpackC4(float* dstPtr, const float* srcPtr, size_t area, size_t depth) {
  MS_ASSERT(dstPtr != nullptr);
  MS_ASSERT(srcPtr != nullptr);
  int cur = 0;
  for (size_t step = 0; step < depth; step++) {
    auto plane = step / CAL_STEP;
    auto offset = step % CAL_STEP;
    auto srcPlane = plane * area * CAL_STEP + srcPtr;
    for (size_t i = 0; i < area; i++) {
      dstPtr[cur++] = srcPlane[CAL_STEP * i + offset];
    }
  }
}

void MSUInt8ToInt16WithOffsetC4Common(int16_t* dstPtr, const uint8_t* srcPtr, size_t zeroPoint, size_t sizeQuad,
                                      size_t dstStride, size_t srcStride) {
  MS_ASSERT(dstPtr != nullptr);
  MS_ASSERT(srcPtr != nullptr);
  for (size_t step = 0; step < sizeQuad; step++) {
    auto dstZ = dstPtr + (dstStride / sizeof(int16_t)) * step;
    auto srcZ = srcPtr + (srcStride / sizeof(uint8_t)) * step;
    for (int i = 0; i < CAL_STEP; i++) {
      dstZ[i] = (int16_t)((int32_t)srcZ[i] - (int32_t)zeroPoint);
    }
  }
}

void MSUInt8ToInt16WithOffsetC4Fast(int16_t* colAddr, const uint8_t* srcStart, size_t zeroPoint, size_t sizeQuad,
                                    size_t depthQuad, size_t dstZStep, size_t srcZStep) {
  MS_ASSERT(colAddr != nullptr);
  MS_ASSERT(srcStart != nullptr);
  for (size_t step = 0; step < depthQuad; step++) {
    auto dstZ = colAddr + (dstZStep / sizeof(int16_t)) * step;
    auto srcZ = srcStart + (srcZStep / sizeof(uint8_t)) * step;
    MSUInt8ToInt16WithOffsetC4Common(dstZ, srcZ, zeroPoint, sizeQuad, CAL_STEP * sizeof(int16_t),
                                     CAL_STEP * sizeof(uint8_t));
  }
}
#endif

void MSPackC4Uint8(uint8_t* dstPtr, const uint8_t* srcPtr, size_t area, size_t depth) {
  MS_ASSERT(dstPtr != nullptr);
  MS_ASSERT(srcPtr != nullptr);
  int cur = 0;
  size_t size = area * UP_DIV(depth, CAL_STEP) * CAL_STEP * sizeof(uint8_t);
  (void)memset(dstPtr, 0, size);
  for (size_t step = 0; step < depth; step++) {
    auto plane = step / CAL_STEP;
    auto offset = step % CAL_STEP;
    auto dstPlane = plane * area * CAL_STEP + dstPtr;
    for (size_t x = 0; x < area; ++x) {
      dstPlane[CAL_STEP * x + offset] = srcPtr[cur++];
    }
  }
}

void MSUnpackC4Uint8(uint8_t* dstPtr, const uint8_t* srcPtr, size_t area, size_t depth) {
  if (dstPtr == nullptr || srcPtr == nullptr) {
    return;
  }
  int cur = 0;
  for (size_t step = 0; step < depth; step++) {
    auto srcPlane = (step / CAL_STEP) * area * CAL_STEP + srcPtr;
    for (size_t i = 0; i < area; i++) {
      dstPtr[cur++] = srcPlane[CAL_STEP * i + (step % CAL_STEP)];
    }
  }
}
#ifdef MS_USE_NEON
static STATUS MSTensorConvertLowDimTo4Dim(float* dst, const float* src, size_t area, size_t depth) {
  if (1 == depth) {
    auto zeroValue = vmovq_n_f32(0.0f);
    int areaC4 = static_cast<int>(area / CAL_STEP);
    int remain = areaC4 * CAL_STEP;
    for (int i = 0; i < areaC4; ++i) {
      auto srcCur = src + CAL_STEP * i;
      auto dstCur = dst + CAL_STEP * CAL_STEP * i;
      auto srcValue = vld1q_f32(srcCur);
      float32x4x4_t dstValue;
      dstValue.val[0] = srcValue;
      dstValue.val[1] = zeroValue;
      dstValue.val[2] = zeroValue;
      dstValue.val[3] = zeroValue;
      vst4q_f32(dstCur, dstValue);
    }
    for (int i = remain; i < area; ++i) {
      dst[CAL_STEP * i + 0] = src[i];
      dst[CAL_STEP * i + 1] = 0.0f;
      dst[CAL_STEP * i + 2] = 0.0f;
      dst[CAL_STEP * i + 3] = 0.0f;
    }
    return RET_OK;
  }
  if (3 == depth) {
    auto zeroValue = vmovq_n_f32(0.0f);
    int areaC4 = static_cast<int>(area / CAL_STEP);
    int remain = areaC4 * CAL_STEP;
    for (int i = 0; i < areaC4; ++i) {
      auto srcCur = src + 12 * i;
      auto dstCur = dst + 16 * i;
      auto srcValue = vld3q_f32(srcCur);
      float32x4x4_t dstValue;
      dstValue.val[0] = srcValue.val[0];
      dstValue.val[1] = srcValue.val[1];
      dstValue.val[2] = srcValue.val[2];
      dstValue.val[3] = zeroValue;
      vst4q_f32(dstCur, dstValue);
    }
    for (int i = remain; i < area; ++i) {
      dst[CAL_STEP * i + 0] = src[3 * i + 0];
      dst[CAL_STEP * i + 1] = src[3 * i + 1];
      dst[CAL_STEP * i + 2] = src[3 * i + 2];
      dst[CAL_STEP * i + 3] = 0.0f;
    }
    return RET_OK;
  }
  return RET_NO_CHANGE;
}
#endif

void NHWCToNC4HW4(const float* srcData, float* dstData, size_t area, size_t n, size_t c, int tid, int threadNum) {
  if (threadNum == 0) {
    return;
  }
  int cDiv4 = c / CAL_STEP;
  int cMod4 = c % CAL_STEP;
  int cAlign = cDiv4 * CAL_STEP;
  int aDivT = area / threadNum;
  int aModT = area % threadNum;
  int aAligh = aDivT * (tid + 1);
  for (int ni = 0; ni < n; ++ni) {
    auto src = srcData + ni * area * c;
    auto dst = dstData + ni * area * UP_DIV(c, CAL_STEP) * CAL_STEP;

#ifdef MS_USE_NEON
    if (c == 1 || c == 3) {
      if (tid == 0) {
        auto convertStatus = MSTensorConvertLowDimTo4Dim(dst, src, area, c);
        if (convertStatus == RET_OK) {
          continue;
        }
      } else {
        continue;
      }
    }
#endif

    //  for (size_t hi = tid; hi < area; hi += threadNum) {
    for (size_t hi = tid * aDivT; hi < aAligh; ++hi) {
      auto srcHeight = src + hi * c;
      auto dstHeight = dst + hi * CAL_STEP;
      for (int ci = 0; ci < cDiv4; ++ci) {
#ifdef MS_USE_NEON
        vst1q_f32(dstHeight + CAL_STEP * ci * area, vld1q_f32(srcHeight + CAL_STEP * ci));
#else
        for (int i = 0; i < CAL_STEP; ++i) {
          dstHeight[ci * area * CAL_STEP + i] = srcHeight[CAL_STEP * ci + i];
        }
#endif
      }
    }
    if (tid != 0) {
      continue;
    }
    if (aModT != 0) {
      for (size_t hi = aDivT * threadNum; hi < area; ++hi) {
        auto srcHeight = src + hi * c;
        auto dstHeight = dst + hi * CAL_STEP;
        for (int ci = 0; ci < cDiv4; ++ci) {
#ifdef MS_USE_NEON
          vst1q_f32(dstHeight + CAL_STEP * ci * area, vld1q_f32(srcHeight + CAL_STEP * ci));
#else
          for (int i = 0; i < CAL_STEP; ++i) {
            dstHeight[ci * area * CAL_STEP + i] = srcHeight[CAL_STEP * ci + i];
          }
#endif
        }
      }
    }
    if (cMod4 == 0) {
      continue;
    }

    auto srcAlign = src + cAlign;
    auto dstAlign = dst + area * cAlign;

#ifdef MS_USE_NEON
    auto zeroVector = vdupq_n_f32(0.0f);
#endif

    for (size_t hi = 0; hi < area; ++hi) {
      auto srcHeight = srcAlign + hi * c;
      auto dstHeight = dstAlign + hi * CAL_STEP;
#ifdef MS_USE_NEON
      vst1q_f32(dstHeight, zeroVector);
#else
      for (int i = 0; i < CAL_STEP; ++i) {
        dstHeight[i] = 0;
      }
#endif
      for (int ci = 0; ci < cMod4; ++ci) {
        dstHeight[ci] = srcHeight[ci];
      }
    }
  }
}

void NHWCToNC4HW4Uint8(const uint8_t* srcData, uint8_t* dstData, size_t area, size_t n, size_t c, int tid,
                       int threadNum) {
  if (threadNum == 0) {
    return;
  }
  int cDiv4 = c / CAL_STEP;
  int cMod4 = c % CAL_STEP;
  int cAlign = cDiv4 * CAL_STEP;
  int aDivT = area / threadNum;
  int aModT = area % threadNum;
  int aAligh = aDivT * (tid + 1);
  for (int ni = 0; ni < n; ++ni) {
    auto src = srcData + ni * area * c;
    auto dst = dstData + ni * area * UP_DIV(c, CAL_STEP) * CAL_STEP;

    for (size_t hi = tid * aDivT; hi < aAligh; ++hi) {
      auto srcHeight = src + hi * c;
      auto dstHeight = dst + hi * CAL_STEP;
      for (int ci = 0; ci < cDiv4; ++ci) {
        for (int i = 0; i < CAL_STEP; ++i) {
          dstHeight[ci * area * CAL_STEP + i] = srcHeight[CAL_STEP * ci + i];
        }
      }
    }
    if (tid != 0) {
      continue;
    }
    if (aModT != 0) {
      for (size_t hi = aDivT * threadNum; hi < area; ++hi) {
        auto srcHeight = src + hi * c;
        auto dstHeight = dst + hi * CAL_STEP;
        for (int ci = 0; ci < cDiv4; ++ci) {
          for (int i = 0; i < CAL_STEP; ++i) {
            dstHeight[ci * area * CAL_STEP + i] = srcHeight[CAL_STEP * ci + i];
          }
        }
      }
    }
    if (cMod4 == 0) {
      continue;
    }

    auto srcAlign = src + cAlign;
    auto dstAlign = dst + area * cAlign;

    for (size_t hi = 0; hi < area; ++hi) {
      auto srcHeight = srcAlign + hi * c;
      auto dstHeight = dstAlign + hi * CAL_STEP;
      for (int i = 0; i < CAL_STEP; ++i) {
        dstHeight[i] = 0;
      }
      for (int ci = 0; ci < cMod4; ++ci) {
        dstHeight[ci] = srcHeight[ci];
      }
    }
  }
}

void NC4HW4ToNHWC(const float* srcData, float* dstData, size_t area, size_t n, size_t c, int tid, int threadNum) {
  if (threadNum == 0) {
    return;
  }
  int cDiv4 = c / CAL_STEP;
  int cMod4 = c % CAL_STEP;
  int cAlign = cDiv4 * CAL_STEP;
  int aDivT = area / threadNum;
  int aModT = area % threadNum;
  int aAligh = aDivT * (tid + 1);
  for (int ni = 0; ni < n; ++ni) {
    auto src = srcData + ni * area * UP_DIV(c, CAL_STEP) * CAL_STEP;
    auto dst = dstData + ni * area * c;

    for (size_t hi = tid * aDivT; hi < aAligh; ++hi) {
      auto srcHeight = src + hi * CAL_STEP;
      auto dstHeight = dst + hi * c;
      for (int ci = 0; ci < cDiv4; ++ci) {
#ifdef MS_USE_NEON
        vst1q_f32(dstHeight + CAL_STEP * ci, vld1q_f32(srcHeight + CAL_STEP * ci * area));
#else
        for (int i = 0; i < CAL_STEP; ++i) {
          dstHeight[ci * CAL_STEP + i] = srcHeight[CAL_STEP * ci * area + i];
        }
#endif
      }
    }

    if (tid != 0) {
      continue;
    }
    if (aModT != 0) {
      for (size_t hi = aDivT * threadNum; hi < area; ++hi) {
        auto srcHeight = src + hi * CAL_STEP;
        auto dstHeight = dst + hi * c;
        for (int ci = 0; ci < cDiv4; ++ci) {
#ifdef MS_USE_NEON
          vst1q_f32(dstHeight + CAL_STEP * ci, vld1q_f32(srcHeight + CAL_STEP * ci * area));
#else
          for (int i = 0; i < CAL_STEP; ++i) {
            dstHeight[ci * CAL_STEP + i] = srcHeight[CAL_STEP * ci * area + i];
          }
#endif
        }
      }
    }
    if (cMod4 != 0) {
      auto srcAlign = src + area * cAlign;
      auto dstAlign = dst + cAlign;

      for (size_t hi = 0; hi < area; ++hi) {
        auto srcHeight = srcAlign + hi * CAL_STEP;
        auto dstHeight = dstAlign + hi * c;

        for (int ci = 0; ci < cMod4; ++ci) {
          dstHeight[ci] = srcHeight[ci];
        }
      }
    }
  }
}

void NC4HW4ToNHWCUint8(const uint8_t* srcData, uint8_t* dstData, size_t area, size_t n, size_t c, int tid,
                       int threadNum) {
  if (threadNum == 0) {
    return;
  }
  int cDiv4 = c / CAL_STEP;
  int cMod4 = c % CAL_STEP;
  int cAlign = cDiv4 * CAL_STEP;
  int aDivT = area / threadNum;
  int aModT = area % threadNum;
  int aAligh = aDivT * (tid + 1);
  for (int ni = 0; ni < n; ++ni) {
    auto src = srcData + ni * area * UP_DIV(c, CAL_STEP) * CAL_STEP;
    auto dst = dstData + ni * area * c;

    for (size_t hi = tid * aDivT; hi < aAligh; ++hi) {
      auto srcHeight = src + hi * CAL_STEP;
      auto dstHeight = dst + hi * c;
      for (int ci = 0; ci < cDiv4; ++ci) {
        // todo neon
        for (int i = 0; i < CAL_STEP; ++i) {
          dstHeight[ci * CAL_STEP + i] = srcHeight[CAL_STEP * ci * area + i];
        }
      }
    }

    if (tid != 0) {
      continue;
    }
    if (aModT != 0) {
      for (size_t hi = aDivT * threadNum; hi < area; ++hi) {
        auto srcHeight = src + hi * CAL_STEP;
        auto dstHeight = dst + hi * c;
        for (int ci = 0; ci < cDiv4; ++ci) {
          // todo neon
          for (int i = 0; i < CAL_STEP; ++i) {
            dstHeight[ci * CAL_STEP + i] = srcHeight[CAL_STEP * ci * area + i];
          }
        }
      }
    }
    if (cMod4 != 0) {
      auto srcAlign = src + area * cAlign;
      auto dstAlign = dst + cAlign;

      for (size_t hi = 0; hi < area; ++hi) {
        auto srcHeight = srcAlign + hi * CAL_STEP;
        auto dstHeight = dstAlign + hi * c;

        for (int ci = 0; ci < cMod4; ++ci) {
          dstHeight[ci] = srcHeight[ci];
        }
      }
    }
  }
}

int NchwToNc4hw4(Tensor* input, Tensor* output) {
  if (input == nullptr || output == nullptr) {
    MS_LOGE("input tensor or output tensor is nullptr");
    return RET_ERROR;
  }
  MS_ASSERT(input->GetFormat() == Format_NCHW);
  MS_ASSERT(output->GetFormat() == Format_NC4HW4);
  int batch = static_cast<int>(input->Batch());
  int channel = static_cast<int>(input->Channel());
  int area = static_cast<int>(input->Width()) * static_cast<int>(input->Height());
  int inputStride = input->GetElementSize() / batch;
  int outputStride = output->GetElementSize() / batch;
  DataType dt = input->GetDataType();

  MS_ASSERT(input->GetData());
  MS_ASSERT(output->GetData());

  if (dt == DataType_DT_FLOAT) {
    for (int i = 0; i < batch; ++i) {
      MSPackC4(reinterpret_cast<float*>(output->GetData()) + outputStride * i,
               (const float*)input->GetData() + inputStride * i, area, channel);
    }
  } else if (dt == DataType_DT_UINT8) {
    for (int i = 0; i < batch; ++i) {
      MSPackC4Uint8(reinterpret_cast<uint8_t*>(output->GetData()) + outputStride * i,
                    (const uint8_t*)input->GetData() + inputStride * i, area, channel);
    }
  } else {
    return RET_ERROR;
  }

  return RET_OK;
}

int Nc4hw4ToNchw(Tensor* input, Tensor* output) {
  if (input == nullptr || output == nullptr) {
    MS_LOGE("input tensor or output tensor is nullptr");
    return RET_ERROR;
  }
  MS_ASSERT(input->GetFormat() == Format_NC4HW4);
  MS_ASSERT(output->GetFormat() == Format_NCHW);
  int batch = static_cast<int>(input->Batch());
  int channel = static_cast<int>(input->Channel());
  int area = static_cast<int>(input->Width()) * static_cast<int>(input->Height());
  int inputStride = input->GetElementSize() / batch;
  int outputStride = output->GetElementSize() / batch;
  DataType dt = input->GetDataType();

  MS_ASSERT(input->GetData());
  MS_ASSERT(output->GetData());

  if (dt == DataType_DT_FLOAT) {
    for (int i = 0; i < batch; ++i) {
      MSUnpackC4(reinterpret_cast<float*>(output->GetData()) + outputStride * i,
                 (const float*)input->GetData() + inputStride * i, area, channel);
    }
  } else if (dt == DataType_DT_UINT8) {
    for (int i = 0; i < batch; ++i) {
      MSUnpackC4Uint8(reinterpret_cast<uint8_t*>(output->GetData()) + outputStride * i,
                      (const uint8_t*)input->GetData() + inputStride * i, area, channel);
    }
  } else {
    return RET_ERROR;
  }

  return RET_OK;
}

int axisNhwcToNchw(int nhwc_axis) {
  int nchw_axis = -1;
  switch (nhwc_axis) {
    case NHWC_N:
      nchw_axis = NCHW_N;
      break;
    case NHWC_C:
      nchw_axis = NCHW_C;
      break;
    case NHWC_H:
      nchw_axis = NCHW_H;
      break;
    case NHWC_W:
      nchw_axis = NCHW_W;
      break;
  }
  return nchw_axis;
}

void MSExp(float* dst, const float* src, size_t dataSize) {
  int countC8 = (int)dataSize / 8;
  if (countC8 > 0) {
    // Align to eight so asm is easier to write
    static float parameters[] = {(float)log(2.0f), 1.0f / (float)log(2.0f), 1.0f, 1.0f, 0.5f, 1.0f / 6.0f, 1.0f / 24.0f,
                                 1.0f / 120.0f};
    MSExpC8(dst, src, parameters, countC8);
  }
  int remain = countC8 * 8;
  auto param = log(2.0f);
  float xLimit = 87;
  for (int i = remain; i < dataSize; i++) {
    auto x = -src[i];
    x = MSMAX(x, -xLimit);
    x = MSMIN(x, xLimit);

    int div = (x / param);
    int div2 = (div + 127) << 23;
    auto xReamin = x - div * param;
    float expBasic = *(float*)(&div2);

    auto t = xReamin;
    auto expRemain = ((((1.0f / 120 * t + 1.0f / 24) * t + 1.0f / 6) * t + 0.5f) * t + 1.0f) * t + 1.0f;
    dst[i] = expBasic * expRemain;
  }
}

// restore weight data from float32 to int8
int RestoreFilter(const OpDef& opDef, Tensor* filter) {
  if (filter->GetDataType() != DataType_DT_UINT8) {
    MS_LOGE("invalid filter's datatype %d", filter->GetDataType());
    return RET_ERROR;
  }
  // do restore
  auto quantParams = filter->GetQuantParams();
  int64_t channels = filter->Batch();
  if (quantParams.size() != channels) {
#if defined(__arm__)
    MS_LOGE("quantParams size %u vs channel %lld ", quantParams.size(), channels);
#else
    MS_LOGE("quantParams size %lu vs channel %ld ", quantParams.size(), channels);
#endif
    return RET_ERROR;
  }
  int64_t perChannelSize = filter->GetElementSize() / channels;
  uint8_t *quantData = new uint8_t[filter->GetElementSize()];
  memcpy(quantData, filter->GetData(), filter->GetElementSize()*sizeof(uint8_t));
  // set new datatype
  filter->SetDataType(DataType_DT_FLOAT);
  filter->ReallocData();
  auto* fData = (float *)filter->GetData();
  for (size_t i = 0; i < channels; i++) {
    auto param = quantParams.at(i);
    auto scale = param.scale;
    auto zeroPoint = param.zeroPoint;
    for (int64_t j = 0; j < perChannelSize; j++) {
      fData[perChannelSize * i + j] = static_cast<float>(((quantData[perChannelSize * i + j]) - zeroPoint) * scale);
    }
  }

  delete []quantData;
  return RET_OK;
}

int RestoreMulWeight(const OpDef& opDef, Tensor* filter) {
  if (filter->GetDataType() != DataType_DT_UINT8) {
    MS_LOGE("invalid filter's datatype %d", filter->GetDataType());
    return RET_ERROR;
  }
  // parse quant parmas
  auto quantParams = filter->GetQuantParams();
  if (quantParams.size() != 1) {
    MS_LOGE("filter of mulOp should only have one channel, got %zu", quantParams.size());
    return RET_ERROR;
  }

  // do restore
  int64_t elementSize = filter->GetElementSize();
  uint8_t* quantData = new uint8_t[elementSize];
  memcpy(quantData, filter->GetData(), elementSize*sizeof(uint8_t));

  // set new datatype
  filter->SetDataType(DataType_DT_FLOAT);
  filter->ReallocData();
  auto* fData = (float*)filter->GetData();

  auto param = quantParams.front();
  auto scale = param.scale;
  auto zeroPoint = param.zeroPoint;
  for (int64_t j = 0; j < elementSize; j++) {
    fData[j] = static_cast<float>((quantData[j] - zeroPoint) * scale);
  }

  delete []quantData;

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
