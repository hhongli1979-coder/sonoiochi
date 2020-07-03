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

#include "convolution_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"
#include "csrc/runtime/runtime_api.h"
#include "common_c/utils.h"

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

#define UNIT 4
#define SRC_UNIT 16
#define SRC_C4_UNIT 4

extern "C" {
void MSQuanToDestUint8(uint8_t* outputInTile, const int32_t* gemmOutputAddr, const int32_t* biasData, size_t ocUnit,
                       size_t realDstCount, size_t dstZStep, size_t srcZstep,
                       const ConvolutionUint8::QuanParameter* parameter);
void MSLoadU8AndSum(int32_t* inputSum, int8_t* colAddr, const uint8_t* inputOrigin, size_t srcZStep, size_t icDiv8,
                    size_t realDstCount, size_t mFilterOffset);
void MSGemmint8to32_8x4_Unit(int32_t* dst, const int8_t* src, const int8_t* weight, const int32_t* inputSummer,
                             size_t src_depth_quad, size_t dst_step, size_t dst_depth_quad);
}

#ifndef MS_USE_NEON
void MSGemmint8to32_8x4_Uinit_optimized(int32_t* dst, const int8_t* src, const int8_t* weight, size_t src_depth_quad,
                                        size_t dst_step, size_t dst_depth_quad, const int32_t* inputSummer) {
  int DST_XUNIT = 24;
  for (int dz = 0; dz < dst_depth_quad; ++dz) {
    auto weight_dz = weight + src_depth_quad * dz * SRC_UNIT;
    auto dst_z = dst + dz * dst_step / sizeof(int32_t);
    for (int w = 0; w < DST_XUNIT; ++w) {
      auto dst_x = dst_z + UNIT * w;
      (void)memset(dst_x, 0, UNIT * sizeof(int32_t));
      auto src_x = src + UNIT * w;
      for (int sz = 0; sz < src_depth_quad; ++sz) {
        auto weight_sz = weight_dz + sz * SRC_UNIT;
        auto src_z = src_x + sz * DST_XUNIT * UNIT;
        for (int j = 0; j < UNIT; ++j) {
          auto weight_j = weight_sz + UNIT * j;
          for (int i = 0; i < UNIT; ++i) {
            auto s0 = (int32_t)(src_z[i + 0]);
            auto s1 = (int32_t)(weight_j[i + 0]);
            dst_x[j] += s0 * s1;
          }
        }
      }
      for (int j = 0; j < UNIT; ++j) {
        dst_x[j] -= inputSummer[w];
      }
    }
  }
}

void MSGemmint8to32_8x4_Unit(int32_t* dst, const int8_t* src, const int8_t* weight, const int32_t* inputSummer,
                             size_t src_depth_quad, size_t dst_step, size_t dst_depth_quad) {
  int DST_XUNIT = 4;
  for (int dz = 0; dz < dst_depth_quad; ++dz) {
    auto weight_dz = weight + src_depth_quad * dz * SRC_UNIT * UNIT;
    auto dst_z = dst + dz * dst_step / sizeof(int32_t);
    for (int w = 0; w < DST_XUNIT; ++w) {
      auto dst_x = dst_z + 4 * w;
      (void)memset(dst_x, 0, UNIT * sizeof(int32_t));
      auto src_x = src + SRC_UNIT * w;
      for (int sz = 0; sz < src_depth_quad; ++sz) {
        auto weight_sz = weight_dz + SRC_UNIT * UNIT * sz;
        auto src_z = src_x + sz * DST_XUNIT * SRC_UNIT;
        for (int j = 0; j < UNIT; ++j) {
          auto weight_j = weight_sz + j * SRC_UNIT;
          for (int i = 0; i < SRC_UNIT; ++i) {
            auto s0 = (int32_t)(src_z[i + 0]);
            auto s1 = (int32_t)(weight_j[i + 0]);
            dst_x[j] += s0 * s1;
          }
        }
      }
      for (int j = 0; j < UNIT; ++j) {
        dst_x[j] -= inputSummer[w];
      }
    }
  }
}

void MSLoadU8AndSum(int32_t* inputSum, int8_t* colAddr, const uint8_t* inputOrigin, size_t srcZStep, size_t icDiv8,
                    size_t realDstCount, size_t mFilterOffset) {
  int DST_XUNIT = 4;
  for (int i = 0; i < realDstCount; ++i) {
    inputSum[i] = 0;
    auto colAddrI = colAddr + SRC_UNIT * i;
    auto inputK = inputOrigin + UNIT * i;
    for (int sz = 0; sz < icDiv8; ++sz) {
      auto inputZ0 = inputK + srcZStep * (SRC_C4_UNIT * sz + 0);
      auto inputZ1 = inputK + srcZStep * (SRC_C4_UNIT * sz + 1);
      auto inputZ2 = inputK + srcZStep * (SRC_C4_UNIT * sz + 2);
      auto inputZ3 = inputK + srcZStep * (SRC_C4_UNIT * sz + 3);
      auto indexOutside = sz;

      auto dstK0 = colAddrI + indexOutside * SRC_UNIT * DST_XUNIT;
      auto dstK1 = dstK0 + UNIT;
      auto dstK2 = dstK1 + UNIT;
      auto dstK3 = dstK2 + UNIT;
      for (int u = 0; u < UNIT; ++u) {
        dstK0[u] = (int)inputZ0[u] - 128;
        dstK1[u] = (int)inputZ1[u] - 128;
        dstK2[u] = (int)inputZ2[u] - 128;
        dstK3[u] = (int)inputZ3[u] - 128;
        inputSum[i] += ((int32_t)dstK0[u] + (int32_t)dstK1[u] + (int32_t)dstK2[u] + (int32_t)dstK3[u]) * mFilterOffset;
      }
    }
  }
}

void MSQuanToDestUint8(uint8_t* outputInTile, const int32_t* gemmOutputAddr, const int32_t* biasData, size_t ocUnit,
                       size_t realDstCount, size_t dstZStep, size_t srcZstep,
                       const ConvolutionUint8::QuanParameter* parameter) {
  dstZStep = dstZStep / sizeof(uint8_t);
  srcZstep = srcZstep / sizeof(int32_t);
  for (int dz = 0; dz < ocUnit; ++dz) {
    auto dstZ = outputInTile + dz * dstZStep;
    auto srcZ = gemmOutputAddr + dz * srcZstep;
    auto biasZ = biasData + dz * UNIT;
    for (int x = 0; x < realDstCount; ++x) {
      auto dstX = dstZ + x * UNIT;
      auto srcX = srcZ + x * UNIT;
      for (int i = 0; i < UNIT; i++) {
        int result = srcX[i];
        int acc = result + biasZ[i];
        acc = RoundingDivideByPOT(
          SaturatingRoundingDoublingHighMul(acc * (1 << parameter->outputShiftBefore), parameter->outputMultiplier),
          -parameter->outputShiftAfter);
        acc += parameter->outputOffset;
        acc = std::max(acc, parameter->outputActivationMin);
        acc = std::min(acc, parameter->outputActivationMax);
        dstX[i] = static_cast<uint8_t>(acc);
      }
    }
  }
}
#endif

namespace mindspore {
namespace predict_c {
ConvolutionUint8::ConvolutionUint8(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs,
                                   const OpDef& opDef, const InnerContext* ctx, const OpDesc& desc)
    : OpConv(inputs, outputs, opDef, ctx, desc) {
  fmk = opDef.fmkType();
  support_optimize_ops_ = ctx->support_optimize_ops;
}

ConvolutionUint8::~ConvolutionUint8() {
  delete colBuff;
  delete tempBuffer;
  delete tempDstBuffer;
  delete tempInputSum;
  delete tWeight;
  delete reOrderWeight;
  delete quanParameter;
  delete im2ColParamter;
  delete[](biasData);
}

void ConvolutionUint8::SetIm2colParam() {
  im2ColParamter = new Im2ColParameter;
  im2ColParamter->iw = inputWidth;
  im2ColParamter->ih = inputHeight;
  im2ColParamter->ow = outputWidth;
  im2ColParamter->oh = outputHeight;
  im2ColParamter->dilateX = dilateW;
  im2ColParamter->dilateY = dilateH;
  im2ColParamter->strideX = strideW;
  im2ColParamter->strideY = strideH;
  im2ColParamter->kernelX = kernelW;
  im2ColParamter->kernelY = kernelH;
  im2ColParamter->padX = padW;
  im2ColParamter->padY = padH;
  im2ColParamter->inputC4 = inputC4;
  im2ColParamter->kernelCountUnit = UP_DIV(inputC4 * kernelW * kernelH, SRC_C4_UNIT);
}

static inline uint32_t fp32_to_bits(float f) {
  union {
    float as_value;
    uint32_t as_bits;
  } fp32 = {f};
  return fp32.as_bits;
}

STATUS ConvolutionUint8::SetQuantParam(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() >= 2);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == inputs.size() + outputs.size());
  MS_ASSERT(quantArgs.at(0) != nullptr);
  inputScale = quantArgs.at(0)->scale;
  inputZeroPoint = quantArgs.at(0)->zeroPoint;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  filterScale = quantArgs.at(1)->scale;
  filterZeroPoint = quantArgs.at(1)->zeroPoint;
  MS_ASSERT(quantArgs.back() != nullptr);
  outputScale = quantArgs[quantArgs.size()-1]->scale;
  outputZeroPoint = quantArgs[quantArgs.size()-1]->zeroPoint;

  const double inputProductScale = inputScale * filterScale;

  MS_ASSERT(inputProductScale >= 0);
  double realMultiplier = inputProductScale / outputScale;
  MS_ASSERT(realMultiplier < 1.0);

  quanParameter = new (std::nothrow) QuanParameter;
  if (quanParameter == nullptr) {
    MS_LOGE("new QuanParameter failed");
    return RET_ERROR;
  }

  int shift;
  if (fmk == FmkType_ONNX) {
    /* Compute requantization parameters */
    const uint32_t scale_bits = fp32_to_bits(realMultiplier);

    /* Multiplier is in [0x40000000, 0x7FFFFF80] range */
    const int32_t multiplier = (int32_t)(((scale_bits & UINT32_C(0x007FFFFF)) | UINT32_C(0x00800000)) << 7);
    assert(multiplier >= INT32_C(0x40000000));
    assert(multiplier <= INT32_C(0x7FFFFF80));

    /* Shift is in [0, 31] range */
    shift = 127 + 31 - 32 - (fp32_to_bits(realMultiplier) >> 23);
    assert(shift >= 0);
    assert(shift < 32);

    quanParameter->outputMultiplier = multiplier;
  } else {
    QuantizeMultiplierSmallerThanOne(realMultiplier, &quanParameter->outputMultiplier, &shift);
  }

  shift = -shift;
  if (shift < 0) {
    quanParameter->outputShiftBefore = 0;
    quanParameter->outputShiftAfter = shift;
  } else {
    quanParameter->outputShiftBefore = shift;
    quanParameter->outputShiftAfter = 0;
  }

  CalculateActivationRangeUint8(activationType, outputZeroPoint, outputScale, &quanParameter->outputActivationMin,
                                &quanParameter->outputActivationMax);

  quanParameter->outputOffset = outputZeroPoint;

  int32_t offsetFilter = filterZeroPoint - 128;
  auto totalKernelCountD8 = UP_DIV(inputC4 * kernelW * kernelH, SRC_C4_UNIT);
  quanParameter->filterOffset = offsetFilter;
  quanParameter->inputOffset = inputZeroPoint - 128;
  quanParameter->offsetAdd = quanParameter->filterOffset * quanParameter->inputOffset * totalKernelCountD8 * SRC_UNIT;
  return RET_OK;
}

void ConvolutionUint8::SetC4WeightBias(const Vector<Tensor*>& inputs) {
  int32_t offsetFilter = filterZeroPoint - 128;
  int32_t offSet = inputC4 * kernelH * kernelW;
  int kernelCount = kernelW * kernelH;
  auto src = static_cast<uint8_t*>(weight->GetData());

  int64_t vec[] = {outputC4, inputC4, kernelH * kernelW, SRC_UNIT};

  Vector<int64_t> dims(vec, sizeof(vec)/sizeof(vec[0]));
  reOrderWeight = new Tensor(DataType_DT_INT8, dims, Format_NCHW);
  reOrderWeight->MallocData();
  (void)memset(reinterpret_cast<int8_t*>(reOrderWeight->GetData()), (int8_t)(offsetFilter),
               reOrderWeight->GetDataSize());
  auto dst = static_cast<int8_t*>(reOrderWeight->GetData());
  dims.clear();
  dims.push_back(outputC4);
  dims.push_back(4);
  Unique_ptr<Tensor> weightSumTensor(new Tensor(DataType_DT_INT32, dims, Format_NCHW));
  weightSumTensor->MallocData();
  (void)memset(reinterpret_cast<int32_t*>(weightSumTensor->GetData()), 0, weightSumTensor->GetDataSize());
  auto weightSum = reinterpret_cast<int32_t*>(weightSumTensor->GetData());
  for (int i = 0; i < outputChannel; ++i) {
    weightSum[i] = (int32_t)(offsetFilter)*inputC4 * kernelH * kernelW * UNIT;
  }

  auto weightBlock = kernelW * kernelH * SRC_UNIT;
  // weight format : hwio -> oc/4, (hw ic/4) / 2, oc4, (hw ic/4) % 2 ic4
  for (int k = 0; k < kernelCount; ++k) {
    auto srcK = src + k * inputChannel * outputChannel;
    auto dstK = dst + k * SRC_UNIT;
    for (int y = 0; y < inputChannel; ++y) {
      int yOutSide = y / UNIT;
      int yInSide = y % UNIT;

      auto dstY = dstK + yOutSide * weightBlock + yInSide;
      auto srcY = srcK + y * outputChannel;

      for (int x = 0; x < outputChannel; ++x) {
        int xOutSide = x / UNIT;
        int xInside = x % UNIT;

        auto dstX = dstY + xOutSide * reOrderWeight->Stride(0) + xInside * UNIT;
        auto srcX = srcY + x;
        dstX[0] = (int)srcX[0] - 128;
        if (dstX[0] == -128) {
          dstX[0] = -127;
        }
        weightSum[x] += ((int32_t)dstX[0] - (int32_t)offsetFilter);
      }
    }
  }

  int64_t tmpVec[] = {MSGN_UP4(outputChannel)};
  auto biasTensor = MallocBias(inputs, Vector<int64_t >(tmpVec, sizeof(tmpVec)/sizeof(tmpVec[0])));
  if (biasTensor == nullptr) {
    MS_LOGE("Malloc bias failed.")
    return;
  }
  auto originBiasData = (int32_t*)biasTensor->GetData();

  biasData = static_cast<int32_t*>(malloc(sizeof(int32_t) * outputC4 * 4));
  (void)memset(biasData, 0, sizeof(int32_t) * outputC4 * 4);
  // Sum[0, kernelW*kernelH*sz](x-x0)*(w-w0) = Sum(xw) - Sum(x)*w0 - Sum(w)*x0 + x0w0*(kernelW*kernelH*sz)
  // Let bias[oz] = bias[oz] - Sum[0, kernelW*kernelH*sz](w)*x0 + x0w0*(kernelW*kernelH*sz)
  for (int i = 0; i < outputChannel; ++i) {
    biasData[i] = originBiasData[i] - weightSum[i] * quanParameter->inputOffset +
                  quanParameter->filterOffset * quanParameter->inputOffset * offSet * UNIT;
  }
  delete biasTensor;
}

void ConvolutionUint8::InitWeightBias(const Vector<Tensor*>& inputs) {
  int32_t offsetFilter = filterZeroPoint - 128;
  auto totalKernelCountD8 = UP_DIV(inputC4 * kernelW * kernelH, SRC_C4_UNIT);
  int kernelCount = kernelW * kernelH;

  auto src = static_cast<uint8_t*>(weight->GetData());

  int64_t vec[] = {outputC4, totalKernelCountD8, UNIT, SRC_UNIT};
  tWeight = new Tensor(DataType_DT_INT8, Vector<int64_t >(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW, nullptr);
  tWeight->SetStride();
  tWeight->MallocData();
  (void)memset(reinterpret_cast<int8_t*>(tWeight->GetData()), (int8_t)offsetFilter, tWeight->GetDataSize());
  auto dst = static_cast<int8_t*>(tWeight->GetData());

  int64_t tmpVec[] = {outputC4, 4};
  Unique_ptr<Tensor> weightSumTensor(new Tensor(DataType_DT_INT32, Vector<int64_t >(tmpVec, sizeof(tmpVec)/sizeof(tmpVec[0])), Format_NCHW, nullptr));
  weightSumTensor->MallocData();
  (void)memset(reinterpret_cast<int32_t*>(weightSumTensor->GetData()), 0, weightSumTensor->GetDataSize());
  auto weightSum = reinterpret_cast<int32_t*>(weightSumTensor->GetData());
  for (int i = 0; i < outputChannel; ++i) {
    weightSum[i] = (int32_t)offsetFilter * totalKernelCountD8 * SRC_UNIT;
  }

  // weight format : hwio -> oc/4, (hw ic/4) / 2, oc4, (hw ic/4) % 2 ic4
  for (int k = 0; k < kernelCount; ++k) {
    auto srcK = src + k * inputChannel * outputChannel;
    for (int y = 0; y < inputChannel; ++y) {
      int yOutSide = y / UNIT;
      int yInside = y % UNIT;
      int yIndex = yOutSide + k * inputC4;
      int ySubOutside = yIndex / SRC_C4_UNIT;
      int ySubInside = yIndex % SRC_C4_UNIT;

      auto dstY = dst + ySubOutside * UNIT * SRC_UNIT + ySubInside * UNIT + yInside;
      auto srcY = srcK + y * outputChannel;

      for (int x = 0; x < outputChannel; ++x) {
        int xOutSide = x / UNIT;
        int xInside = x % UNIT;

        auto dstX = dstY + xOutSide * tWeight->Stride(0) + xInside * SRC_UNIT;
        auto srcX = srcY + x;
        dstX[0] = (int)srcX[0] - 128;
        if (dstX[0] == -128) {
          dstX[0] = -127;
        }
        weightSum[x] += ((int32_t)dstX[0] - (int32_t)offsetFilter);
      }
    }
  }

  int64_t tmpV[] = {MSGN_UP4(outputChannel)};
  auto biasTensor = MallocBias(inputs, Vector<int64_t>(tmpV, sizeof(tmpV)/sizeof(tmpV[0])));
  if (biasTensor == nullptr) {
    MS_LOGE("Malloc bias failed.")
    return;
  }
  auto originBiasData = (int32_t*)biasTensor->GetData();

  biasData = static_cast<int32_t*>(malloc(sizeof(int32_t) * outputC4 * 4));
  (void)memset(biasData, 0, sizeof(int32_t) * outputC4 * 4);
  // Sum[0, kernelW*kernelH*sz](x-x0)*(w-w0) = Sum(xw) - Sum(x)*w0 - Sum(w)*x0 + x0w0*(kernelW*kernelH*sz)
  // Let bias[oz] = bias[oz] - Sum[0, kernelW*kernelH*sz](w)*x0 + x0w0*(kernelW*kernelH*sz)
  for (int i = 0; i < outputChannel; ++i) {
    biasData[i] = originBiasData[i] - weightSum[i] * quanParameter->inputOffset + quanParameter->offsetAdd;
  }
  delete biasTensor;
}

int ConvolutionUint8::Init(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  // Input filter is of the following dimensions:
  // [ filter_rows, filter_cols, in_depth, out_depth]

  ConvBase::Init(inputs, outputs);

#ifdef MS_USE_NEON
#ifdef __aarch64__
  DST_XUNIT = 4;
#else
  DST_XUNIT = 2;
  support_optimize_ops_ = false;
#endif
#endif

#ifdef __aarch64__
//  if (support_optimize_ops_) {
//    void* optimize_op_handler = OptimizeModule::GetInstance()->optimize_op_handler_;
//    if (optimize_op_handler != nullptr) {
//      dlerror();
//      *(void**)(&gemm_func) = dlsym(optimize_op_handler, "MSGemmint8to32_8x4_Uinit_optimized_handler");
//      auto dlopen_error = dlerror();
//      if (dlopen_error != nullptr) {
//        MS_LOGW("load gemm func failed! %s", dlopen_error);
//        support_optimize_ops_ = false;
//      }
//
//      if (support_optimize_ops_) {
//        DST_XUNIT = 24;
//      }
//    } else {
//      support_optimize_ops_ = false;
//    }
//  }
#endif

#ifndef MS_USE_NEON
  support_optimize_ops_ = true;
  DST_XUNIT = 24;
  gemm_func = MSGemmint8to32_8x4_Uinit_optimized;
#endif

  SetIm2colParam();

  auto status = SetQuantParam(inputs, outputs);
  if (status != RET_OK) {
    MS_LOGE("SetQuantParam failed: %d", status);
    return status;
  }

  if (support_optimize_ops_) {
    SetC4WeightBias(inputs);
  } else {
    InitWeightBias(inputs);
  }

  auto kernelCountUnit = im2ColParamter->kernelCountUnit;
  int tileCount = UP_DIV(outputWidth * outputHeight, DST_XUNIT);
  threadCount = std::max(threadCount, 1);
  threadCount = std::min(threadCount, tileCount);

  // for C4
  {
    int64_t vec[] = {threadCount, DST_XUNIT, inputC4 * kernelH * kernelW * 4};
    colBuff =
      new Tensor(DataType_DT_INT8, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW, nullptr);
    colBuff->MallocData();
    (void)memset(colBuff->GetData(), 0, colBuff->GetDataSize());
    colBuff->SetStride();
  }

  // for C16
  {
    int64_t vec[] = {threadCount, DST_XUNIT, kernelCountUnit * SRC_UNIT};
    tempBuffer = new Tensor(DataType_DT_INT8, Vector<int64_t>(vec, sizeof(vec[0])), Format_NCHW, nullptr);
    tempBuffer->MallocData();
    (void)memset(tempBuffer->GetData(), 0, tempBuffer->GetDataSize());
    tempBuffer->SetStride();
  }

  {
    int64_t vec[] = {threadCount, DST_XUNIT, outputC4 * UNIT};
    tempDstBuffer = new Tensor(DataType_DT_INT32, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW, nullptr);
    tempDstBuffer->SetStride();
    tempDstBuffer->MallocData();
    (void)memset((int32_t*)tempDstBuffer->GetData(), 0, tempDstBuffer->GetDataSize());
  }
  {
    int64_t vec[] = {threadCount, DST_XUNIT};
    tempInputSum = new Tensor(DataType_DT_INT32, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW, nullptr);
    tempInputSum->MallocData();
    (void)memset(tempInputSum->GetData(), 0, tempInputSum->GetDataSize());
  }

  return RET_OK;
}

static void Im2ColC4(int32_t* inputSum, int8_t* colAddr, const uint8_t* inputOrigin,
                     const ConvolutionUint8::QuanParameter* quanParamter,
                     const ConvolutionUint8::Im2ColParameter* im2ColParameter, size_t xIndexStart, size_t realDstCount,
                     int DST_XUNIT) {
  auto ih = im2ColParameter->ih;
  auto iw = im2ColParameter->iw;
  auto kh = im2ColParameter->kernelY;
  auto kw = im2ColParameter->kernelX;
  auto dilateX = im2ColParameter->dilateX;
  auto dilateY = im2ColParameter->dilateY;
  auto inputC4 = im2ColParameter->inputC4;
  auto srcZStep = iw * ih * UNIT;
  int colBufferSize = kh * kw * inputC4 * DST_XUNIT * UNIT * sizeof(uint8_t);
  (void)memset(colAddr, (int8_t)quanParamter->inputOffset, colBufferSize);
  for (int i = 0; i < realDstCount; ++i) {
    int index = xIndexStart + i;
    int ox = index % im2ColParameter->ow;
    int oy = index / im2ColParameter->ow;
    int sxSta = ox * im2ColParameter->strideX - im2ColParameter->padX;
    int sySta = oy * im2ColParameter->strideY - im2ColParameter->padY;
    auto colAddrI = colAddr + i * UNIT;
    for (int ky = 0; ky < kh; ++ky) {
      auto sy = sySta + ky * dilateY;
      if (sy < 0 || sy >= ih) {
        continue;
      }
      for (int kx = 0; kx < kw; ++kx) {
        auto sx = sxSta + kx * dilateX;
        if (sx < 0 || sx >= iw) {
          continue;
        }
        auto src = inputOrigin + sx * UNIT + sy * UNIT * iw;
        auto dst = colAddrI + UNIT * DST_XUNIT * (kx + ky * kw);
        for (int sz = 0; sz < inputC4; ++sz) {
          auto dstK = dst + UNIT * DST_XUNIT * kh * kw * sz;
          auto inputZ = src + srcZStep * sz;
          for (int j = 0; j < UNIT; ++j) {
            dstK[j] = (int32_t)inputZ[j] - 128;
          }
        }
      }
    }

    int32_t inputSumValue = 0;
    for (int j = 0; j < kh * kw * inputC4; ++j) {
      auto colAddrIJ = colAddrI + j * UNIT * DST_XUNIT;
      for (int k = 0; k < UNIT; ++k) {
        inputSumValue += colAddrIJ[k];
      }
    }
    inputSum[i] = inputSumValue * quanParamter->filterOffset;
  }
}

static void _im2ColCommon(int32_t* inputSum, int8_t* colAddr, const uint8_t* inputOrigin,
                          const ConvolutionUint8::QuanParameter* quanParamter,
                          const ConvolutionUint8::Im2ColParameter* im2ColParameter, size_t xIndexStart,
                          size_t realDstCount, int DST_XUNIT) {
  int colBufferSize = im2ColParameter->kernelCountUnit * DST_XUNIT * SRC_UNIT * sizeof(uint8_t);
  (void)memset(colAddr, (int8_t)quanParamter->inputOffset, colBufferSize);
  auto ih = im2ColParameter->ih;
  auto iw = im2ColParameter->iw;
  auto kh = im2ColParameter->kernelY;
  auto kw = im2ColParameter->kernelX;
  auto dilateX = im2ColParameter->dilateX;
  auto dilateY = im2ColParameter->dilateY;
  auto inputC4 = im2ColParameter->inputC4;
  auto srcZStep = iw * ih * UNIT;
  int countSumC8 = im2ColParameter->kernelCountUnit;
  for (int i = 0; i < realDstCount; ++i) {
    int xIndex = (int)xIndexStart + i;
    int ox = xIndex % im2ColParameter->ow;
    int oy = xIndex / im2ColParameter->ow;

    int sx = ox * im2ColParameter->strideX - im2ColParameter->padX;
    int sy = oy * im2ColParameter->strideY - im2ColParameter->padY;

    int sfy = MSMAX(0, (UP_DIV(-sy, im2ColParameter->dilateX)));
    int efy = MSMIN(kh, UP_DIV(ih - sy, im2ColParameter->dilateY));
    int sfx = MSMAX(0, (UP_DIV(-sx, im2ColParameter->dilateX)));
    int efx = MSMIN(kw, UP_DIV(iw - sx, im2ColParameter->dilateX));
    int fyC = efy - sfy;
    int fxC = efx - sfx;

    auto colAddrI = colAddr + SRC_UNIT * i;
    auto inputOffset = inputOrigin + (sx + sy * iw) * UNIT + (sfx * dilateX) * UNIT + (sfy * dilateY) * iw * UNIT;
    auto indexOffset = (sfy * kw + sfx) * inputC4;
    for (int fy = 0; fy < fyC; ++fy) {
      for (int fx = 0; fx < fxC; ++fx) {
        auto inputK = inputOffset + (fx * dilateX) * UNIT + (fy * dilateY) * iw * UNIT;
        auto indexStart = indexOffset + (fy * kw + fx) * inputC4;
        for (int sz = 0; sz < inputC4; ++sz) {
          auto inputZ = inputK + srcZStep * sz;
          auto index = indexStart + sz;
          auto indexInside = index % SRC_C4_UNIT;
          auto indexOutside = index / SRC_C4_UNIT;

          auto dstK = colAddrI + indexOutside * SRC_UNIT * DST_XUNIT + UNIT * indexInside;
          for (int j = 0; j < UNIT; ++j) {
            dstK[j] = (int32_t)inputZ[j] - 128;
          }
        }
      }
    }
    int32_t inputSumValue = 0;
#ifdef MS_USE_NEON
    int32x2_t inputSumValueC4 = vmov_n_s32(0);
#endif
    for (int j = 0; j < countSumC8; ++j) {
      auto colAddrIJ = colAddrI + j * SRC_UNIT * DST_XUNIT;
#ifdef MS_USE_NEON
      auto p0 = vld1_s8(colAddrIJ + 0);
      auto p1 = vld1_s8(colAddrIJ + 8);
      auto q0 = vpaddl_s8(p0);
      auto q1 = vpaddl_s8(p1);
      inputSumValueC4 += vpaddl_s16(q0);
      inputSumValueC4 += vpaddl_s16(q1);
#else
      for (int k = 0; k < SRC_UNIT; ++k) {
        inputSumValue += colAddrIJ[k];
      }
#endif
    }
#ifdef MS_USE_NEON
    inputSumValue = inputSumValueC4[0] + inputSumValueC4[1];
#endif
    inputSum[i] = inputSumValue * quanParamter->filterOffset;
  }
}

int ConvUint8Run(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  auto conv = (ConvolutionUint8*)cdata;
  conv->DoExecute(task_id);
  return RET_OK;
}

int ConvolutionUint8::DoExecute(int tId) {
  if (support_optimize_ops_) {
    auto colAddr = (int8_t*)colBuff->GetData() + tId * colBuff->Stride(0);
    auto gemmOutputAddr = (int32_t*)tempDstBuffer->GetData() + tId * tempDstBuffer->Stride(0);
    auto inputSum = (int32_t*)tempInputSum->GetData() + tempInputSum->Stride(0) * tId;

    for (int tIndex = tId; tIndex < outputCountTile; tIndex += threadCount) {
      int xIndexStart = tIndex * DST_XUNIT;
      int realDstCount = MSMIN(outputCount - xIndexStart, DST_XUNIT);
      // Im2Col
      Im2ColC4(inputSum, colAddr, inputOrigin, quanParameter, im2ColParamter, xIndexStart, realDstCount, DST_XUNIT);

      gemm_func(gemmOutputAddr, colAddr, weightOrigin, inputC4 * kernelW * kernelH, UNIT * DST_XUNIT * sizeof(int32_t),
                outputC4, inputSum);

      /*Copy Data to Real Output*/
      auto outputInTile = outputOrigin + xIndexStart * UNIT;
      MSQuanToDestUint8(outputInTile, gemmOutputAddr, biasData, outputC4, realDstCount,
                        outputCount * UNIT * sizeof(uint8_t), DST_XUNIT * UNIT * sizeof(int32_t), quanParameter);
    }

    return RET_OK;
  } else {
    auto colAddr = (int8_t*)tempBuffer->GetData() + tId * tempBuffer->Stride(0);
    auto gemmOutputAddr = (int32_t*)tempDstBuffer->GetData() + tId * tempDstBuffer->Stride(0);
    auto inputSum = (int32_t*)tempInputSum->GetData() + tempInputSum->Stride(0) * tId;

    for (int tIndex = tId; tIndex < outputCountTile; tIndex += threadCount) {
      auto gemmFunction = MSGemmint8to32_8x4_Unit;
      int xIndexStart = tIndex * DST_XUNIT;
      int realDstCount = MSMIN(outputCount - xIndexStart, DST_XUNIT);
      /*Im2Col Begin*/
      if (fastMode) {
        MSLoadU8AndSum(inputSum, colAddr, inputOrigin + UNIT * xIndexStart, inputWidth * inputHeight * UNIT,
                       inputC4 / SRC_C4_UNIT, realDstCount, quanParameter->filterOffset);
      } else {
        _im2ColCommon(inputSum, colAddr, inputOrigin, quanParameter, im2ColParamter, xIndexStart, realDstCount,
                      DST_XUNIT);
      }

      /*Im2Col End*/
      // GEMM
      gemmFunction(gemmOutputAddr, colAddr, weightOrigin, inputSum, kernelCountUnit, UNIT * DST_XUNIT * sizeof(int32_t),
                   outputC4);
      /*Copy Data to Real Output*/
      auto outputInTile = outputOrigin + xIndexStart * UNIT;
      MSQuanToDestUint8(outputInTile, gemmOutputAddr, biasData, outputC4, realDstCount,
                        outputCount * UNIT * sizeof(uint8_t), DST_XUNIT * UNIT * sizeof(int32_t), quanParameter);
    }

    return RET_OK;
  }
}

int ConvolutionUint8::Execute(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  // Input tensor is of the following dimensions:
  // [ batch, in_rows, in_cols, in_depth ]

  MS_ASSERT(outputs.size() == 1);

  auto ret = PreExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PreExecute failed");
    return ret;
  }

  Tensor* input = inputs[0];
  input->SetStride();
  auto output = outputs[0];
  output->SetStride();

  const int strideX = im2ColParamter->strideX;
  const int strideY = im2ColParamter->strideY;
  auto batchs = input->Batch();

  kernelCountUnit = im2ColParamter->kernelCountUnit;
  outputCount = outputWidth * outputHeight;
  outputCountTile = UP_DIV(outputCount, DST_XUNIT);

  fastMode = kernelW == 1 && kernelH == 1 && strideX == 1 && strideY == 1 && im2ColParamter->padY == 0 &&
             im2ColParamter->padX == 0 && inputC4 % SRC_C4_UNIT == 0;

  for (int batchIndex = 0; batchIndex < batchs; ++batchIndex) {
    inputOrigin = (uint8_t*)input->GetData() + batchIndex * input->Stride(0);
    if (support_optimize_ops_) {
      weightOrigin = (int8_t*)reOrderWeight->GetData();
    } else {
      weightOrigin = (int8_t*)tWeight->GetData();
    }

    outputOrigin = (uint8_t*)output->GetData() + batchIndex * output->Stride(0);

    auto ret = LiteBackendParallelLaunch(ConvUint8Run, this, threadCount);
    if (ret != RET_OK) {
      return ret;
    }
  }
  ret = PostExecute(inputs, outputs, Format_NC4HW4);
  if (ret != RET_OK) {
    MS_LOGE("PostExecute failed");
    return ret;
  }

  return RET_OK;
}

int ConvolutionUint8::ReSize(const Vector<Tensor*>& inputs, const Vector<Tensor*>& outputs) {
  ConvBase::Init(inputs, outputs);

  SetIm2colParam();
  auto kernelCountUnit = im2ColParamter->kernelCountUnit;
  int tileCount = UP_DIV(outputWidth * outputHeight, DST_XUNIT);
  threadCount = std::max(threadCount, 1);
  threadCount = std::min(threadCount, tileCount);

  if (tempBuffer != nullptr) {
    delete (tempBuffer);
  }

  int64_t vec[] = {threadCount, DST_XUNIT, kernelCountUnit * SRC_UNIT};
  tempBuffer = new Tensor(DataType_DT_INT8, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW, nullptr);
  tempBuffer->MallocData();
  (void)memset(tempBuffer->GetData(), 0, tempBuffer->GetDataSize());
  tempBuffer->SetStride();

  if (tempDstBuffer != nullptr) {
    delete (tempDstBuffer);
  }
  int64_t tmpVec[] = {threadCount, DST_XUNIT, outputC4 * UNIT};
  tempDstBuffer = new Tensor(DataType_DT_INT32, Vector<int64_t>(tmpVec, 3), Format_NCHW, nullptr);
  tempDstBuffer->SetStride();
  tempDstBuffer->MallocData();
  (void)memset((int32_t*)tempDstBuffer->GetData(), 0, tempDstBuffer->GetDataSize());

  if (tempInputSum != nullptr) {
    delete (tempInputSum);
  }
  int64_t tmpV1[] = {threadCount, DST_XUNIT};
  tempInputSum = new Tensor(DataType_DT_INT32, Vector<int64_t>(tmpV1, 2), Format_NCHW, nullptr);
  tempInputSum->MallocData();
  (void)memset(tempInputSum->GetData(), 0, tempInputSum->GetDataSize());

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
