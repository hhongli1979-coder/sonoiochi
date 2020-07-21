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

#include "limits.h"
#include "op_common.h"
#include "csrc/operator/cpu/common/op_float4.h"
#include "convolution_winogard.h"
#include "csrc/operator/cpu/common/winograd_utils.h"
#include "csrc/runtime/runtime_api.h"

namespace mindspore {
namespace predict_c {
ConvolutionWinograd::ConvolutionWinograd(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                                         const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc, int unit)
    : OpConv(inputs, outputs, opDef, ctx, desc), originWeight(GetWeight(inputs)), dstUnit(unit) {
  impl = "convolutionWinograd";
}

ConvolutionWinograd::~ConvolutionWinograd() {
  if (transWeight != nullptr) {
    delete transWeight;
    transWeight = nullptr;
  }
  if (mBias != nullptr) {
    delete mBias;
    mBias = nullptr;
  }
  if (matrixG != nullptr) {
    delete matrixG;
    matrixG = nullptr;
  }
  if (matrixGT != nullptr) {
    delete matrixGT;
    matrixGT = nullptr;
  }
  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }
  if (transformMidBuffer != nullptr) {
    delete transformMidBuffer;
    transformMidBuffer = nullptr;
  }
}

int ConvolutionWinograd::ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (matrixG != nullptr) {
    delete matrixG;
    matrixG = nullptr;
  }
  if (matrixGT != nullptr) {
    delete matrixGT;
    matrixGT = nullptr;
  }
  if (tiledBuffer != nullptr) {
    delete tiledBuffer;
    tiledBuffer = nullptr;
  }
  if (transformMidBuffer != nullptr) {
    delete transformMidBuffer;
    transformMidBuffer = nullptr;
  }

  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("ReSize Init failed, error: %d", ret);
    return RET_ERROR;
  }

  srcUnit = dstUnit + kernelW - 1;
  int64_t tmp = (int64_t)srcUnit * (int64_t)srcUnit;
  if ((INT_MAX < tmp) || (INT_MIN > tmp)) {
    return RET_ERROR;
  }
  srcUnit2 = srcUnit * srcUnit;
  wUnit = UP_DIV(outputWidth, dstUnit);
  hUnit = UP_DIV(outputHeight, dstUnit);

  /* get matix G and GT */
  GetMatrixG();

  /* Get input and output transfromer*/
  inputTransform = WinogradUtils::InputTransform(static_cast<int>(srcUnit), static_cast<int>(srcUnit));
  outputTransform = WinogradUtils::OutputTransform(static_cast<int>(srcUnit), static_cast<int>(dstUnit));

  /* Set tiled buffer */
  ret = SetTiledBuffer();
  if (ret != RET_OK) {
    MS_LOGE("ReSize Set tiled buffer failed.");
    return RET_ERROR;
  }

  /* Set transform mid buffer */
  ret = SetTransformBuffer();
  if (ret != RET_OK) {
    MS_LOGE("ReSize Set transform mid buffer failed.");
    return RET_ERROR;
  }
  return RET_OK;
}

void ConvolutionWinograd::InputTransform(int xIndex, int computeUnit, float *_srcOrigin, float *midBuffer0,
                                         float *midBuffer1) {
  int64_t inC4Block = inputWidth * inputHeight * 4;
  int dstZStep = computeUnit * 4;
  int64_t unitStep = inputC4 * computeUnit * 4;

  for (int xi = 0; xi < computeUnit; ++xi) {
    auto index = xIndex + xi;

    int64_t srcX = (index % wUnit) * dstUnit - padW;
    int64_t srcY = (index / wUnit) * dstUnit - padH;
    int64_t startX = MSMAX(0, srcX) - srcX;
    int64_t startY = MSMAX(0, srcY) - srcY;
    int64_t endX = MSMIN(srcX + srcUnit, inputWidth) - srcX;
    int64_t endY = MSMIN(srcY + srcUnit, inputHeight) - srcY;
    int64_t transWidth = endX - startX;
    int64_t transHeight = endY - startY;
    int64_t count = 4 * transWidth;

    int64_t srcBaseOffest = (srcX + srcY * inputWidth) * 4;
    int dstBaseOffest = 4 * xi;
    if (transWidth == srcUnit && transHeight == srcUnit) {
      for (int z = 0; z < inputC4; z++) {
        int64_t srcOffest = srcBaseOffest + z * inC4Block;
        for (int i = 0; i < srcUnit; i++) {
          auto srcPtr = inputPtr + srcOffest + 4 * i * inputWidth;
          inputTransform(srcPtr, midBuffer1 + 4 * i, 4, static_cast<size_t>(4 * srcUnit));
        }

        int dstOffest = dstBaseOffest + z * dstZStep;
        for (int i = 0; i < srcUnit; i++) {
          inputTransform(midBuffer1 + 4 * i * srcUnit, _srcOrigin + dstOffest + i * unitStep, 4,
                         static_cast<size_t>(unitStep * srcUnit));
        }
      }
    } else {
      for (int z = 0; z < inputC4; z++) {
        int64_t tempOffest = srcBaseOffest + z * inC4Block;
        size_t size = transformMidBuffer->Stride(1) * sizeof(float);
        (void)memset(midBuffer0, 0, size);
        if (count > 0) {
          size_t cpySize = count * sizeof(float);
          for (int64_t yy = startY; yy < endY; ++yy) {
            int64_t srcOffest = tempOffest + 4 * inputWidth * yy + startX * 4;
            int64_t dstOffest = yy * srcUnit * 4 + startX * 4;
            (void)memcpy(midBuffer0 + dstOffest, inputPtr + srcOffest, cpySize);
          }
        }

        for (int i = 0; i < srcUnit; i++) {
          auto srcPtr = midBuffer0 + 4 * i * srcUnit;
          inputTransform(srcPtr, midBuffer1 + 4 * i, 4, static_cast<size_t>(4 * srcUnit));
        }

        int dstOffest = dstBaseOffest + z * dstZStep;
        if (0 >= srcUnit) {
          return;
        }
        for (int i = 0; i < srcUnit; i++) {
          inputTransform(midBuffer1 + 4 * i * srcUnit, _srcOrigin + dstOffest + i * unitStep, 4,
                         static_cast<size_t>(unitStep * srcUnit));
        }
      }
    }
  }
}

void ConvolutionWinograd::Multi(int computeUnit, const float *_srcOrigin, float *_dstOrigin) {
  auto weightPtr = static_cast<float *>(transWeight->GetData());

  if (computeUnit == CONVOLUTION_TILED_NUMBER) {
    for (int i = 0; i < srcUnit2; ++i) {
      MSGemmFloatUnit_4(_dstOrigin + i * outputC4 * 4 * computeUnit, _srcOrigin + i * inputC4 * 4 * computeUnit,
                        weightPtr + i * 16 * inputC4 * outputC4, static_cast<size_t>(inputC4),
                        static_cast<size_t>(computeUnit) * 4, static_cast<size_t>(outputC4), 0);
    }
  } else {
    if (0 >= srcUnit2) {
      return;
    }
    for (int i = 0; i < srcUnit2; ++i) {
      MSGemmFloatCommon_4(_dstOrigin + i * outputC4 * 4 * computeUnit, _srcOrigin + i * inputC4 * 4 * computeUnit,
                          weightPtr + i * 16 * inputC4 * outputC4, static_cast<size_t>(inputC4),
                          static_cast<size_t>(computeUnit) * 4, static_cast<size_t>(outputC4),
                          static_cast<size_t>(computeUnit), 0);
    }
  }
}

void ConvolutionWinograd::OutputTransform(int xIndex, int xC, const float *_dstOrigin, float *midBuffer0,
                                          float *midBuffer1) {
  auto bias = static_cast<float *>(mBias->GetData());
  auto postFunc = postFunction;
  auto dstUnit2 = dstUnit * dstUnit;

  int srcZStep = xC * 4;
  int64_t dstZStep = outputWidth * outputHeight * 4;
  int64_t unitStep = outputC4 * xC * 4;
  for (int xi = 0; xi < xC; ++xi) {
    auto index = xIndex + xi;

    int64_t dstX = (index % wUnit) * dstUnit;
    int64_t dstY = (index / wUnit) * dstUnit;

    int64_t endY = MSMIN(dstY + dstUnit, outputHeight) - dstY;
    int64_t endX = MSMIN(dstX + dstUnit, outputWidth) - dstX;

    int64_t count = endX * 4;

    int dstBaseOffest = 4 * xi;
    int64_t srcBaseOffest = 4 * (dstX + dstY * outputWidth);
    if (endX == dstUnit) {
      for (int z = 0; z < outputC4; ++z) {
        int64_t dstOffest = dstBaseOffest + z * srcZStep;
        for (int i = 0; i < srcUnit; ++i) {
          outputTransform(_dstOrigin + dstOffest + i * unitStep, midBuffer0 + i * dstUnit * 4,
                          static_cast<size_t>(srcUnit * unitStep), 4);
        }

        int64_t tempOffest = srcBaseOffest + z * dstZStep;
        auto biasPtr = bias + 4 * z;
        for (int i = 0; i < endY; ++i) {
          int64_t dstOffest = tempOffest + i * 4 * outputWidth;
          outputTransform(midBuffer0 + i * 4, outputPtr + dstOffest, 4 * static_cast<size_t>(dstUnit), 4);
          postFunc(outputPtr + dstOffest, biasPtr, static_cast<size_t>(dstUnit), 1);
        }
      }
    } else {
      for (int z = 0; z < outputC4; ++z) {
        int dstOffest = dstBaseOffest + z * srcZStep;
        for (int i = 0; i < srcUnit; ++i) {
          outputTransform(_dstOrigin + dstOffest + i * unitStep, midBuffer0 + i * dstUnit * 4,
                          static_cast<size_t>(srcUnit * unitStep), 4);
        }

        int64_t tempOffest = srcBaseOffest + z * dstZStep;
        auto biasPtr = bias + 4 * z;
        for (int i = 0; i < endY; ++i) {
          outputTransform(midBuffer0 + i * 4, midBuffer1 + i * dstUnit * 4, 4 * static_cast<size_t>(dstUnit), 4);
        }

        // postFunction
        postFunc(midBuffer1, biasPtr, static_cast<size_t>(dstUnit2), 1);

        if (0 >= endY) {
          return;
        }

        for (int yy = 0; yy < endY; ++yy) {
          int64_t srcOffest = yy * 4 * dstUnit;
          int64_t dstOffest = tempOffest + yy * 4 * outputWidth;
          (void)memcpy(outputPtr + dstOffest, midBuffer1 + srcOffest, count * sizeof(float));
        }
      }
    }
  }
}

void ConvolutionWinograd::Compute(const int tId) {
  auto totalCount = wUnit * hUnit;

  int64_t newThreadCount = std::max(threadCount, 1);
  int64_t tileCount = UP_DIV(totalCount, CONVOLUTION_TILED_NUMBER);
  newThreadCount = newThreadCount > tileCount ? tileCount : newThreadCount;

  auto _srcOrigin = static_cast<float *>(tiledBuffer->GetData()) + tId * tiledBuffer->Stride(0);

  auto midBuffer0 = static_cast<float *>(transformMidBuffer->GetData()) + tId * transformMidBuffer->Stride(0);
  auto midBuffer1 = static_cast<float *>(transformMidBuffer->GetData()) + tId * transformMidBuffer->Stride(0) +
                    transformMidBuffer->Stride(1);

  for (int c = tId; c < tileCount; c += newThreadCount) {
    int computedIdx = c * CONVOLUTION_TILED_NUMBER;
    int computeUnit = std::min(static_cast<int>(totalCount - computedIdx), CONVOLUTION_TILED_NUMBER);

    // Input Transform
    InputTransform(computedIdx, computeUnit, _srcOrigin, midBuffer0, midBuffer1);

    // Multi
    float *_dstOrigin = _srcOrigin + computeUnit * (srcUnit2)*inputC4 * 4;
    Multi(computeUnit, _srcOrigin, _dstOrigin);

    // Output Transform
    OutputTransform(computedIdx, computeUnit, _dstOrigin, midBuffer0, midBuffer1);
  }
}

void ConvolutionWinograd::GetMatrixG() {
  matrixG = MatrixGenerator(srcUnit, kernelW);
  matrixGT = MatrixGenerator(kernelW, srcUnit);
  if (srcUnit == 4 && kernelW == 2) {
    WinogradUtils::MatrixG4x2(matrixG);
    WinogradUtils::MatrixGT2x4(matrixGT);
  } else if (srcUnit == 8 && kernelW == 2) {
    WinogradUtils::MatrixG8x2(matrixG);
    WinogradUtils::MatrixGT2x8(matrixGT);
  } else if (srcUnit == 8 && kernelW == 3) {
    WinogradUtils::MatrixG8x3(matrixG);
    WinogradUtils::MatrixGT3x8(matrixGT);
  } else if (srcUnit == 8 && kernelW == 4) {
    WinogradUtils::MatrixG8x4(matrixG);
    WinogradUtils::MatrixGT4x8(matrixGT);
  } else if (srcUnit == 8 && kernelW == 5) {
    WinogradUtils::MatrixG8x5(matrixG);
    WinogradUtils::MatrixGT5x8(matrixGT);
  } else if (srcUnit == 8 && kernelW == 6) {
    WinogradUtils::MatrixG8x6(matrixG);
    WinogradUtils::MatrixGT6x8(matrixGT);
  } else if (srcUnit == 8 && kernelW == 7) {
    WinogradUtils::MatrixG8x7(matrixG);
    WinogradUtils::MatrixGT7x8(matrixGT);
  }
}

int ConvolutionWinograd::SetTiledBuffer() {
  int64_t tmp = 4 * srcUnit2;
  if ((INT_MAX < tmp) || (INT_MIN > tmp)) {
    return RET_ERROR;
  }
  Vector<int64_t> dims = {threadCount, CONVOLUTION_TILED_NUMBER,
                               UP_DIV(inputChannel, 4) + UP_DIV(outputChannel, 4), 4 * srcUnit2};
  tiledBuffer = new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr);

  return RET_OK;
}

int ConvolutionWinograd::SetTransformBuffer() {
  transformMidBuffer =
    new Tensor(DataType_DT_FLOAT, Vector<int64_t>{threadCount, 2, srcUnit2, 4}, Format_NCHW, nullptr);

  return RET_OK;
}

int ConvolutionWinograd::SetTransWeight() {
  Unique_ptr<Tensor> oWeight(new Tensor(DataType_DT_FLOAT,
                                             Vector<int64_t>{outputChannel, inputChannel, kernelW, kernelH},
                                             originWeight->GetFormat(), nullptr));

  oWeight->SetData(static_cast<float *>(originWeight->GetData()));

  transWeight = MallocTransWeight(oWeight.get(), 4, 4);
  if (transWeight == nullptr) {
    MS_LOGE("MallocTransWeight failed!");
    return RET_ERROR;
  }
  transWeight->SetStride();

  /* Transform Kernel */
  TransformWeight(transWeight, oWeight.get());

  oWeight->SetData(nullptr);

  return RET_OK;
}

Tensor *ConvolutionWinograd::MallocTransWeight(Tensor *source, int icUnit, int ocUnit) {
  int64_t inC = source->Channel();
  int64_t outC = source->Batch();
  int64_t height = source->Height();
  int64_t width = source->Width();
  if (height != width || width != matrixG->GetDims().at(1)) {
    MS_LOGE("Height and width should be the same of vec.")
    return nullptr;
  }

  if (icUnit == 0 || ocUnit == 0) {
    MS_LOGE("Divide by zero.");
    return nullptr;
  }

  {
    int64_t inC4 = UP_DIV(inC, icUnit);
    int64_t outC4 = UP_DIV(outC, ocUnit);

    Vector<int64_t> dims = {srcUnit2, outC4, inC4, icUnit, ocUnit};

    std::unique_ptr<Tensor> resTensor(new Tensor(DataType_DT_FLOAT, dims, Format_NCHW, nullptr));
    auto ret = resTensor->MallocData();
    if (ret != RET_OK) {
      MS_LOGE("Malloc tensor resTensor data failed,error:%d", ret);
      resTensor->FreeTensor();
      return nullptr;
    }
    (void)memset(resTensor->GetData(), 0, resTensor->GetDataSize());

    return resTensor.release();
  }
}

void ConvolutionWinograd::TransformWeight(Tensor *weightDest, const Tensor *source) {
  Vector<int64_t> dims = source->GetDims();
  if (dims.empty()) {
    MS_LOGE("GetDims of source tensor failed!");
    return;
  }
  int64_t inC = dims[1];
  int64_t outC = dims[0];

  dims = weightDest->GetDims();
  if (dims.empty()) {
    MS_LOGE("GetDims of source tensor failed!");
    return;
  }
  int64_t icUnit = dims[3];
  int64_t ocUnit = dims[4];

  if (inC % icUnit != 0 || outC % ocUnit != 0) {
    size_t size = weightDest->GetDataSize();
    (void)memset(static_cast<float *>(weightDest->GetData()), 0, size);
  }

  auto M = MatrixGenerator(srcUnit, kernelW);

  auto K = MatrixGenerator(kernelW, kernelW);
  K->FreeData();
  auto TransK = MatrixGenerator(srcUnit, srcUnit);

  auto weightPtr = static_cast<float *>(source->GetData());
  auto TransKData = static_cast<float *>(TransK->GetData());

  for (int oz = 0; oz < outC; ++oz) {
    auto srcOz = weightPtr + oz * inC * kernelW * kernelW;

    int64_t ozC4 = oz / ocUnit;
    int64_t mx = oz % ocUnit;

    auto dstOz = static_cast<float *>(weightDest->GetData()) + weightDest->Stride(1) * ozC4 + mx;
    for (int sz = 0; sz < inC; ++sz) {
      int64_t szC4 = sz / icUnit;
      int64_t my = sz % icUnit;
      auto srcSz = srcOz + kernelW * kernelW * sz;
      K->SetData(srcSz);

      // M = G * K
      auto ret = Matrix::Multi(M, matrixG, K);
      if (ret != RET_OK) {
        MS_LOGE("in TransformWeight Mulit failed, error: %d", ret);
        return;
      }
      // TransK = M*GT
      ret = Matrix::Multi(TransK, M, matrixGT);
      if (ret != RET_OK) {
        MS_LOGE("in TransformWeight Mulit failed, error: %d", ret);
        return;
      }
      auto dstSz = dstOz + szC4 * weightDest->Stride(2) + ocUnit * my;

      if (srcUnit2 < 0) {
        return;
      }
      for (int i = 0; i < srcUnit2; ++i) {
        *(dstSz + i * weightDest->Stride(0)) = TransKData[i];
      }
    }
  }

  delete M;
  K->SetData(nullptr);
  delete K;
  delete TransK;
}

Tensor *ConvolutionWinograd::MatrixGenerator(int64_t height, int64_t width) {
  std::unique_ptr<Tensor> matrixTensor(
    new Tensor(DataType_DT_FLOAT, Vector<int64_t>{height, width}, Format_NCHW, nullptr));
  auto ret = matrixTensor->MallocData();
  if (ret != RET_OK) {
    MS_LOGE("Malloc tensor matrixTensor data failed,error:%d", ret);
    matrixTensor->FreeTensor();
    return nullptr;
  }
  (void)memset(matrixTensor->GetData(), 0, matrixTensor->GetDataSize());

  return matrixTensor.release();
}

int ConvolutionWinograd::Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  if (kernelH != kernelW) {
    return RET_ERROR;
  }

  auto ret = ConvBase::Init(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("Init failed, error: %d", ret);
    return RET_ERROR;
  }

  srcUnit = dstUnit + kernelW - 1;
  int64_t tmp = (int64_t)srcUnit * (int64_t)srcUnit;
  if ((INT_MAX < tmp) || (INT_MIN > tmp)) {
    return RET_ERROR;
  }
  srcUnit2 = srcUnit * srcUnit;
  wUnit = UP_DIV(outputWidth, dstUnit);
  hUnit = UP_DIV(outputHeight, dstUnit);

  /* get matix G and GT */
  GetMatrixG();

  /* Get input and output transfromer*/
  inputTransform = WinogradUtils::InputTransform(static_cast<int>(srcUnit), static_cast<int>(srcUnit));
  outputTransform = WinogradUtils::OutputTransform(static_cast<int>(srcUnit), static_cast<int>(dstUnit));

  mBias = MallocBias(inputs, {UP_DIV(outputChannel, 4), 4});

  /* Set tiled buffer */
  ret = SetTiledBuffer();
  if (ret != RET_OK) {
    MS_LOGE("Set tiled buffer failed.");
    return ret;
  }

  /* Set transform mid buffer */
  ret = SetTransformBuffer();
  if (ret != RET_OK) {
    MS_LOGE("Set transform mid buffer failed.");
    return ret;
  }

  /* Set transformed weight */
  ret = SetTransWeight();
  if (ret != RET_OK) {
    MS_LOGE("Set transWeight failed.");
    return ret;
  }
  GetWeight(inputs)->ResetData();
  return RET_OK;
}

int ConvolutionWinogradRun(int task_id, TVMParallelGroupEnv *penv, void *cdata) {
  auto *ConvWinograd = (ConvolutionWinograd *)cdata;
  ConvWinograd->Compute(task_id);
  return 0;
}

int ConvolutionWinograd::Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
  MS_LOGD("buildin ops: ConvolutionWinograd");
  auto ret = PreExecute(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("in ConvolutionWinograd Execute PreExecute failed, error:%d", ret);
    return RET_ERROR;
  }

  auto input = inputs[0];
  auto output = outputs[0];

  tiledBuffer->MallocData(ctx_->allocator);
  transformMidBuffer->MallocData(ctx_->allocator);

  for (int batchIndex = 0; batchIndex < input->Batch(); batchIndex++) {
    inputPtr = static_cast<float *>(input->GetData()) + batchIndex * input->GetElementSize() / input->Batch();
    outputPtr = static_cast<float *>(output->GetData()) + batchIndex * output->GetElementSize() / output->Batch();
    auto result = LiteBackendParallelLaunch(ConvolutionWinogradRun, this, threadCount);
    if (result != RET_OK) {
      MS_LOGE("in ConvolutionWinograd Execute LiteBackendParallelLaunch failed, error:%d", result);
      tiledBuffer->FreeData();
      transformMidBuffer->FreeData();
      return RET_ERROR;
    }
  }
  tiledBuffer->FreeData();
  transformMidBuffer->FreeData();
  ret = PostExecute(inputs, outputs);
  if (ret != RET_OK) {
    MS_LOGE("in ConvolutionWinograd Execute PostExecute failed, error:%d", ret);
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
