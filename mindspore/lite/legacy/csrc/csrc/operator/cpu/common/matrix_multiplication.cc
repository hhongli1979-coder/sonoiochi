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

#include "csrc/operator/cpu/common/matrix_multiplication.h"

namespace mindspore {
namespace predict_c {
MatrixMultiply::MatrixMultiply(int maxRecursionDepth) : maxRecursionDepth(maxRecursionDepth) {}

MatrixMultiply::~MatrixMultiply() {
  if (aSubTensor != nullptr) {
    aSubTensor->FreeData();
  }
  if (bSubTensor != nullptr) {
    bSubTensor->FreeData();
  }
  if (cSubTensor != nullptr) {
    cSubTensor->FreeData();
  }
}

static int MatrixCopy(float *dstPtr, const float *srcPtr, int step, int dstS, int srcS, int deep) {
  auto copyStep = step * CAL_STEP_SIZE * SIZE_OF_FLOAT;
  if (deep <= 0) {
    return RET_OK;
  }

  for (int i = 0; i < deep; i++) {
    auto srcOff = srcS * i;
    auto dstOff = dstS * i;
    (void)memcpy(dstPtr + dstOff, srcPtr + srcOff, copyStep);
  }
  return RET_OK;
}

//static void MatrixMerge(float *c11, float *c12, float *c21, float *c22, float *aSubPtr, size_t cStride,
//                        size_t aSize0Div, size_t bSize0Div) {
//#ifdef MS_USE_NEON
//  return StrassenMergeCFunction(c11, c12, c21, c22, aSubPtr, cStride, aSize0Div, bSize0Div);
//#else
//  MSMatrixAdd(c12, c12, aSubPtr, aSize0Div, cStride, cStride, aSize0Div * 4, bSize0Div);
//  MSMatrixAdd(c21, c12, c21, aSize0Div, cStride, cStride, cStride, bSize0Div);
//  MSMatrixAdd(c12, c22, c12, aSize0Div, cStride, cStride, cStride, bSize0Div);
//  MSMatrixAdd(c22, c22, c21, aSize0Div, cStride, cStride, cStride, bSize0Div);
//  MSMatrixAdd(c12, c11, c12, aSize0Div, cStride, cStride, cStride, bSize0Div);
//  return;
//#endif
//}

//static bool UseRecursionCheck(int aSize0, int aSize1, int bSize0) {
//  if (aSize0 <= MATMAL_STEP || MOD2(aSize1) != 0 || MOD2(bSize0) != 0) {
//    return false;
//  }
//
//  float totalMem = (DIV2(aSize0) * DIV2(aSize1) * DIV2(bSize0)) * (1 + 1.0f / MATMAL_STEP);
//  float aTSave = 4 * (DIV2(aSize0) * DIV2(aSize1)) * 3;
//  float bTSave = 4 * (4 * DIV2(aSize1) * DIV2(bSize0) * 3);
//  float cTSave = 7 * (DIV2(aSize0) * DIV2(bSize0) * 3);
//
//  return (totalMem - aTSave - bTSave - cTSave) >= 0.0f;
//}
//
//void MatrixMultiply::InitSubTensor(int aSize0Div, int aSize1Div, int bSize0Div) {
//  int64_t aDims[] = {aSize1Div, aSize0Div, A_BLOCK};
//  int64_t bDims[] = {bSize0Div, aSize1Div, B_BLOCK};
//  int64_t cDims[] = {bSize0Div, aSize0Div, A_BLOCK};
//  Vector<int64_t> aShape(aDims, sizeof(aDims)/sizeof(aDims[0]));
//  Vector<int64_t> bShape(bDims, sizeof(bDims)/sizeof(bDims[0]));
//  Vector<int64_t> cShape(cDims, sizeof(cDims)/sizeof(cDims[0]));
//
//  if (aSubTensor != nullptr && !(aSubTensor->CompareShape(aShape))) {
//    aSubTensor->SetDims(aShape);
//    aSubTensor->ReallocData();
//  }
//  if (aSubTensor == nullptr) {
//    aSubTensor = new Tensor(DataType_DT_FLOAT, aShape, Format_NCHW);
//    aSubTensor->MallocData();
//  }
//
//  if (bSubTensor != nullptr && (!bSubTensor->CompareShape(bShape))) {
//    bSubTensor->SetDims(bShape);
//    bSubTensor->ReallocData();
//  }
//  if (bSubTensor == nullptr) {
//    bSubTensor = new Tensor(DataType_DT_FLOAT, bShape, Format_NCHW);
//    bSubTensor->MallocData();
//  }
//
//  if (cSubTensor != nullptr && (!cSubTensor->CompareShape(cShape))) {
//    cSubTensor->SetDims(cShape);
//    cSubTensor->ReallocData();
//  }
//  if (cSubTensor == nullptr) {
//    cSubTensor = new Tensor(DataType_DT_FLOAT, cShape, Format_NCHW);
//    cSubTensor->MallocData();
//  }
//  return;
//}

int MatrixMultiply::CommonMatMalByStep(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix) {
  auto aSize0 = (aMatrix->GetDims())[0];
  auto aSize1 = (aMatrix->GetDims())[1];
  auto bSize0 = (bMatrix->GetDims())[0];

  int iLoop = aSize1 / MATMAL_STEP;
  int iMod = aSize1 % MATMAL_STEP;

  auto aHost = (float *)aMatrix->GetData();
  auto bHost = (float *)bMatrix->GetData();
  auto cHost = (float *)cMatrix->GetData();

  auto aStride = aMatrix->Stride(0);
  auto bStride = bMatrix->Stride(0);
  auto cStride = cMatrix->Stride(0);

  auto bExtraStride = bStride - (bMatrix->GetDims())[1] * (bMatrix->GetDims())[2];

  int64_t vec[] = {aSize0 * MATMAL_STEP * 4};

  Unique_ptr<Tensor> aCopy(new Tensor(DataType_DT_FLOAT, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW));
  aCopy->MallocData();
  auto tmpPtr = (float *)aCopy->GetData();

  if (iLoop > 0) {
    for (int i = 0; i < iLoop; ++i) {
      int xStart = i * MATMAL_STEP;
      int lineCount = MATMAL_STEP * 4;
      auto aStart = aHost + xStart * 4;
      auto ret = MatrixCopy(tmpPtr, aStart, MATMAL_STEP, lineCount, aStride, aSize0);
      if (ret != RET_OK) {
        return ret;
      }

      MSGemmFloatUnit_4(cHost + 4 * xStart, tmpPtr, bHost, aSize0, cStride, bSize0, bExtraStride);
    }
  }

  if (iMod > 0) {
    int xStart = iLoop * MATMAL_STEP;
    int lineCount = iMod * 4;
    auto aStart = aHost + xStart * 4;

    auto ret = MatrixCopy(tmpPtr, aStart, iMod, lineCount, aStride, aSize0);
    if (ret != RET_OK) {
      return ret;
    }

    switch (iMod) {
      case 1: {
        MSGemmFloatOne_4(cHost + 4 * xStart, tmpPtr, bHost, aSize0, cStride, bSize0, bExtraStride);
        break;
      }
      default: {
        MSGemmFloatCommon_4(cHost + 4 * xStart, tmpPtr, bHost, aSize0, cStride, bSize0, iMod, bExtraStride);
      }
    }
  }
  return RET_OK;
}

int MatrixMultiply::CommonMatMalSingle(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix) {
  auto aSize0 = aMatrix->GetDims()[0];
  auto aSize1 = aMatrix->GetDims()[1];
  auto aSize2 = aMatrix->GetDims()[2];

  auto bSize0 = bMatrix->GetDims()[0];
  auto bSize1 = bMatrix->GetDims()[1];
  auto bSize2 = bMatrix->GetDims()[2];

  auto aHost = (float *)aMatrix->GetData();
  auto bHost = (float *)bMatrix->GetData();
  auto cHost = (float *)cMatrix->GetData();

  auto aStride = aMatrix->Stride(0);
  auto bStride = bMatrix->Stride(0);
  auto cStride = cMatrix->Stride(0);
  auto bExtraStride = bStride - bSize1 * bSize2;

  int64_t vec[] = {(int64_t)aMatrix->GetElementSize()};
  Unique_ptr<Tensor> aCopy(
    new Tensor(DataType_DT_FLOAT, Vector<int64_t>(vec, sizeof(vec)/sizeof(vec[0])), Format_NCHW));
  aCopy->MallocData();
  if (aSize1 * aSize2 != aStride) {
    auto tmpPtr = (float *)aCopy->GetData();
    auto ret = MatrixCopy(tmpPtr, aHost, aSize1 * 4 / 4, aSize1 * 4, aStride, aSize0);
    if (ret != RET_OK) {
      return ret;
    }
    aHost = (float *)aCopy->GetData();
  }

  switch (aSize1) {
    case MATMAL_STEP: {
      MSGemmFloatUnit_4(cHost, aHost, bHost, aSize0, cStride, bSize0, bExtraStride);
      break;
    }
    case 1: {
      MSGemmFloatOne_4(cHost, aHost, bHost, aSize0, cStride, bSize0, bExtraStride);
      break;
    }
    default: {
      MSGemmFloatCommon_4(cHost, aHost, bHost, aSize0, cStride, bSize0, aSize1, bExtraStride);
    }
  }

  return RET_OK;
}



int MatrixMultiply::doMatrixMultiplication(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix,
                                           bool bRecursion) {
  auto aSize0 = (aMatrix->GetDims())[0];
  auto aSize1 = (aMatrix->GetDims())[1];
  auto bSize0 = (bMatrix->GetDims())[0];

//  if (bRecursion && UseRecursionCheck(aSize0, aSize1, bSize0)) {
//    return RecursionMatrixmultiply(aMatrix, bMatrix, cMatrix, 0);
//  }

  if (aSize0 <= 0 || aSize1 <= 0 || bSize0 <= 0) {
    return RET_ERROR;
  }

  if (aSize1 > MATMAL_STEP && bSize0 >= CAL_STEP_SIZE && aSize0 >= CAL_STEP_SIZE) {
    return CommonMatMalByStep(aMatrix, bMatrix, cMatrix);
  }

  return CommonMatMalSingle(aMatrix, bMatrix, cMatrix);
}
}  // namespace predict_c
}  // namespace mindspore
