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

#ifndef PREDICT_SRC_OP_COMMON_H_
#define PREDICT_SRC_OP_COMMON_H_
#include <assert.h>
#include <stdio.h>
#include "cinclude/tensor.h"
#include "common_c/mslog.h"
#include "cinclude/errorcode.h"
#include <math.h>
#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

namespace mindspore {
namespace predict_c {
#define MSMIN(x, y) ((x) < (y) ? (x) : (y))
#define MSMAX(x, y) ((x) > (y) ? (x) : (y))

#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define DOWN_DIV(x, y) (((x) - (y) + (1)) / (y))
#define ROUND_UP(x, y) (((x) + (y) - (1)) / (y) * (y))

#define MAX_MALLOC_SIZE 500 * 1024 * 1024
#define MSGN_UP4(x) ROUND_UP((x), 4)
#define MSGN_UP8(x) ROUND_UP((x), 8)

static inline size_t AlignSize(size_t size, size_t align) { return (size + align - 1) & -align; }

Vector<size_t> ComputeStrides(const Vector<int64_t> &shape);

template <typename Tsrc, typename Tdst>
inline STATUS InverseQuantizationInLine(const Tsrc *srcData, Tdst *dstData, size_t shapeSize,
                                        const Vector<QuantArg> &quantParams) {
  MS_ASSERT(srcData != nullptr);
  MS_ASSERT(dstData != nullptr);
  MS_ASSERT(quantParams.size() == 1);  // only support perTensor param

  auto scale = quantParams[0].scale;
  auto zeroPoint = quantParams[0].zeroPoint;
  if (scale == 0) {
    MS_LOGE("Scale can not be zero");
    return RET_ERROR;
  }

  for (size_t i = 0; i < shapeSize; ++i) {
    dstData[i] = (Tdst)((srcData[i] - zeroPoint) * scale);
  }
  return RET_OK;
}

template <typename Tsrc, typename Tdst>
inline STATUS Quantization(const Tsrc *srcData, Tdst *dstData, size_t shapeSize,
                           const Vector<QuantArg> &quantParams) {
  MS_ASSERT(srcData != nullptr);
  MS_ASSERT(dstData != nullptr);
  MS_ASSERT(quantParams.size() == 1);  // only support perTensor param
  auto scale = quantParams[0].scale;
  auto zeroPoint = quantParams[0].zeroPoint;
  if (scale == 0) {
    MS_LOGE("Scale can not be zero");
    return RET_ERROR;
  }

  const auto maxLimit = static_cast<float>(((1 << 8) - 1 - zeroPoint) * scale);
  const auto minLimit = static_cast<float>((0 - zeroPoint) * scale);
  bool useSIMD = true;
  bool useNeon = false;
#if defined(MS_USE_NEON)
  useNeon = true;
#endif

  for (size_t i = 0; i < shapeSize;) {
    if (shapeSize - i < 4) {
      useSIMD = false;
    }
    if (useSIMD && useNeon) {
#if defined(MS_USE_NEON)
      float32x4_t src = vld1q_f32(srcData + i);
      float32x4_t inZp = vdupq_n_f32(zeroPoint);
      float32x4_t inScale = vdupq_n_f32(scale);

      float32x4_t tmp = vminq_f32(src, vdupq_n_f32(maxLimit));
      tmp = vmaxq_f32(tmp, vdupq_n_f32(minLimit));
#if defined(ARM64)
      tmp = vdivq_f32(tmp, inScale);  // div scale
      tmp = vaddq_f32(tmp, inZp);     // + zeroPoint
      auto output = vreinterpretq_u8_s32(vcvtaq_s32_f32(tmp));
      dstData[i + 0] = vgetq_lane_u8(output, 0);
      dstData[i + 1] = vgetq_lane_u8(output, 4);
      dstData[i + 2] = vgetq_lane_u8(output, 8);
      dstData[i + 3] = vgetq_lane_u8(output, 12);
#else
      float32_t singleScale = scale;
      asm volatile("vdiv.f32 %[res], %[value], %[scale]"
                   : [ res ] "=w"(tmp[0])
                   : [ value ] "w"(tmp[0]), [ scale ] "w"(singleScale)
                   :);
      asm volatile("vdiv.f32 %[res], %[value], %[scale]"
                   : [ res ] "=w"(tmp[1])
                   : [ value ] "w"(tmp[1]), [ scale ] "w"(singleScale)
                   :);
      asm volatile("vdiv.f32 %[res], %[value], %[scale]"
                   : [ res ] "=w"(tmp[2])
                   : [ value ] "w"(tmp[2]), [ scale ] "w"(singleScale)
                   :);
      asm volatile("vdiv.f32 %[res], %[value], %[scale]"
                   : [ res ] "=w"(tmp[3])
                   : [ value ] "w"(tmp[3]), [ scale ] "w"(singleScale)
                   :);
      tmp = vaddq_f32(tmp, inZp);  // + zeroPoint
      float32x4_t addRound = vdupq_n_f32(0.5);
      tmp = vaddq_f32(tmp, addRound);  // round nearest
      int32x4_t tmpInt32;
      asm volatile("VCVT.S32.F32 %q0, %q1" : "=w"(tmpInt32) : "w"(tmp) :);

      auto output = vreinterpretq_u8_s32(tmpInt32);
      dstData[i + 0] = vgetq_lane_u8(output, 0);
      dstData[i + 1] = vgetq_lane_u8(output, 4);
      dstData[i + 2] = vgetq_lane_u8(output, 8);
      dstData[i + 3] = vgetq_lane_u8(output, 12);
#endif
      i += 4;
#endif
    } else {
      auto originData = (float)srcData[i];
      float tmp;
      if (originData > maxLimit) {
        tmp = maxLimit;
      } else if (originData < minLimit) {
        tmp = minLimit;
      } else {
        tmp = originData;
      }
      dstData[i] = static_cast<uint8_t>(round(tmp / scale + zeroPoint));
      i++;
    }
  }
  return RET_OK;
}

int InverseQuantization(const Tensor *src, Tensor *dst);
int InverseQuantization(Tensor *tensor);
int Quantization(const Tensor *src, Tensor *dst);

template <typename Tsrc, typename Tdst>
inline void Nchw2Nhwc(const Tsrc *in, Tdst *out, size_t h, size_t w, size_t c, size_t n) {
  const size_t area = w * h;
  const size_t batchStride = area * c;
  for (size_t nn = 0; nn < n; nn++) {
    for (size_t cc = 0; cc < c; ++cc) {
      auto pi = in + nn * batchStride + area * cc;
      for (size_t el = 0; el < area; ++el) {
        out[cc + el * c] = (Tdst)pi[el];
      }
    }
  }
}

// area = h*w
template <typename Tsrc, typename Tdst>
void Nchw2Nhwc(const Tsrc *src, Tdst *dst, size_t area, size_t n, size_t c, int tid, int threadNum) {
  size_t batchStride = area * c;
  for (size_t i = 0; i < n; i++) {
    auto in = src + i * batchStride;
    auto out = dst + i * batchStride;
    for (size_t cc = tid; cc < c; cc += threadNum) {
      auto pi = in + area * cc;

      for (size_t el = 0; el < area; ++el) {
        out[cc + el * c] = (Tdst)pi[el];
      }
    }
  }
}

template <typename Tsrc, typename Tdst>
inline void Nhwc2Nchw(const Tsrc *src, Tdst *dst, size_t area, size_t n, size_t c, int tid, int threadNum) {
  size_t batchStride = area * c;
  for (size_t i = 0; i < n; i++) {
    auto in = src + i * batchStride;
    auto out = dst + i * batchStride;
    for (size_t cc = tid; cc < c; cc += threadNum) {
      auto po = out + area * cc;

      for (size_t el = 0; el < area; ++el) {
        po[el] = (Tdst)in[cc + el * c];
      }
    }
  }
}

template <typename Tsrc, typename Tdst>
inline void Nhwc2Nchw(const Tsrc *in, Tdst *out, size_t h, size_t w, size_t c) {
  const size_t sz = w * h;

  for (auto cc = 0; cc < c; ++cc) {
    auto po = out + sz * cc;

    for (size_t el = 0; el < sz; ++el) {
      po[el] = (Tdst)in[cc + el * c];
    }
  }
}

template <typename T>
void HWCK2KCHW(Tensor *tensor) {
  const auto *weightData = static_cast<const T *>(tensor->GetData());
  T *newData = (T *)malloc(tensor->GetDataSize());
  auto dims = tensor->GetDims();
  auto filterH = dims[0];
  auto filterW = dims[1];
  auto filterC = dims[2];
  auto filterK = dims[3];

  Vector<int64_t> newDims(4);
  newDims[0] = filterK;
  newDims[1] = filterC;
  newDims[2] = filterH;
  newDims[3] = filterW;

  tensor->SetDims(newDims);
  tensor->SetFormat(Format_KCHW);

  // HWCK2KCHW
  for (int h = 0; h < filterH; ++h) {
    for (int w = 0; w < filterW; ++w) {
      for (int c = 0; c < filterC; ++c) {
        for (int k = 0; k < filterK; ++k) {
          auto p1Buff =
            weightData + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          auto p2Buff = newData + ((k * filterC * filterH * filterW) + (c * filterH * filterW) + (h * filterW) + (w));
          *p2Buff = *p1Buff;
        }
      }
    }
  }
  memcpy(tensor->GetData(), newData, tensor->GetDataSize());
  free(newData);
}

template <typename T>
void HWCK2CkHW(Tensor *tensor) {
  const auto *weightData = static_cast<const float *>(tensor->GetData());
  auto *newData = (float *)malloc(tensor->GetElementSize() * sizeof(float));
  auto dims = tensor->GetDims();
  auto filterH = dims[0];
  auto filterW = dims[1];
  auto filterC = dims[2];
  auto filterK = dims[3];

  Vector<int64_t> newDims(4);
  newDims[0] = filterC;
  newDims[1] = filterK;
  newDims[2] = filterH;
  newDims[3] = filterW;

  tensor->SetDims(newDims);
  tensor->SetFormat(Format_CKHW);

  for (int h = 0; h < filterH; ++h) {
    for (int w = 0; w < filterW; ++w) {
      for (int c = 0; c < filterC; ++c) {
        for (int k = 0; k < filterK; ++k) {
          auto p1Buff =
            weightData + ((h * filterW * filterC * filterK) + (w * filterC * filterK) + (c * filterK) + (k));
          auto p2Buff = newData + ((c * filterK * filterH * filterW) + (k * filterH * filterW) + (h * filterW) + (w));
          *p2Buff = *p1Buff;
        }
      }
    }
  }
  memcpy(tensor->GetData(), newData, tensor->GetDataSize());
  free(newData);
}

inline Tensor *GetInput(const Vector<Tensor *> &inputs) { return inputs[0]; }
inline Tensor *GetOutput(const Vector<Tensor *> &outputs) { return outputs[0]; }
inline Tensor *GetWeight(const Vector<Tensor *> &inputs) { return inputs[1]; }
inline Tensor *GetBias(const Vector<Tensor *> &inputs) { return inputs[2]; }

inline Tensor *MallocBias(const Vector<Tensor *> &inputs, const Vector<int64_t> &dims) {
  Tensor *t = nullptr;
  if (inputs[0]->GetDataType() == DataType_DT_UINT8) {
    t = new Tensor(DataType_DT_INT32, dims, Format_NCHW);
  } else if (inputs[0]->GetDataType() == DataType_DT_FLOAT) {
    t = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW);
  } else {
    MS_LOGI("Not support other data types now.");
  }

  if (t != nullptr) {
    t->MallocData();
    auto tDataSize = t->GetDataSize();
    (void)memset(t->GetData(), 0, tDataSize);
    if (inputs.size() == 3 && inputs[2]->GetData() != nullptr) {
      auto weightDataSize = inputs[2]->GetDataSize();
      (void)memcpy(t->GetData(), inputs[2]->GetData(), weightDataSize);
    }
  }
  return t;
}

int Astype(const Tensor &src, Tensor *dst);

void Float32ToFloat16(void *srcdata, void *dstdata, size_t datanum);

void Float16ToFloat32(void *srcdata, void *dstdata, size_t datanum);
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OP_COMMON_H_
