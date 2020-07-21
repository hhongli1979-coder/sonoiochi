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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_MATRIX_MULTIPLICATION_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_MATRIX_MULTIPLICATION_H_

#include <string.h>
#include "cinclude/errorcode.h"
#include "cinclude/tensor.h"
#include "common_c/utils.h"
#include "csrc/operator/cpu/common/conv_func_comm.h"

namespace mindspore {
namespace predict_c {
#define SIZE_OF_FLOAT (sizeof(float))
#define MATMAL_STEP CONVOLUTION_TILED_NUMBER
#define CAL_STEP_SIZE 4

#define A_BLOCK 4
#define B_BLOCK 16

#define A_COUNT 1  // A_BLOCK / CAL_STEP_SIZE
#define B_COUNT 4  // B_BLOCK / CAL_STEP_SIZE

#define DIV2(x) ((x) / 2)
#define MOD2(x) ((x) % 2)


#define InitPtrList                                                                                                 \
  int count = 0;                                                                                                    \
  while (count < 4) {                                                                                               \
    aPtrlist[count] = aPtr + DIV2(count) + A_BLOCK * aSize0Div + MOD2(count) * aStride * aSize1Div;                 \
    APtrList[count].reset(                                                                                          \
      new Tensor(DataType_DT_FLOAT, {aSize1Div, aSize0Div, A_BLOCK}, Format_NCHW, (void *)aPtrlist[count]));        \
    APtrList[count]->SetStride(0, aStride);                                                                         \
                                                                                                                    \
    bPtrList[count] = bPtr + DIV2(count) + B_BLOCK * aSize1Div + MOD2(count) * bStride * bSize0Div;                 \
    BPtrList[count].reset(                                                                                          \
      new Tensor(DataType_DT_FLOAT, {bSize0Div, aSize1Div, B_BLOCK}, Format_NCHW, (void *)bPtrList[count]));        \
    BPtrList[count]->SetStride(0, bStride);                                                                         \
                                                                                                                    \
    cPtrList[count] = cPtr + DIV2(count) + A_BLOCK * aSize0Div + MOD2(count) * cStride * bSize0Div;                 \
    CPtrList[count].reset(                                                                                          \
      new Tensor(DataType_DT_FLOAT, {bSize0Div, aSize0Div, A_BLOCK}, Format_NCHW, (void *)cPtrList[count]));        \
    CPtrList[count]->SetStride(0, cStride);                                                                         \
                                                                                                                    \
    count++;                                                                                                        \
  }

#define ComputeMatrix                                                                                              \
  MSMatrixSub(aSubPtr, aPtrlist[0], aPtrlist[2], aSize0Div *A_COUNT, aSize0Div *A_BLOCK, aStride, aStride,        \
               aSize1Div);                                                                                         \
  MSMatrixSub(bSubPtr, bPtrList[3], bPtrList[1], aSize1Div *B_COUNT, aSize1Div *B_BLOCK, bStride, bStride,        \
               bSize0Div);                                                                                         \
  RecursionMatrixmultiply(aSubTensor, bSubTensor, CPtrList[2].get(), curRecD);                                     \
                                                                                                                   \
  MSMatrixAdd(aSubPtr, aPtrlist[2], aPtrlist[3], aSize0Div *A_COUNT, aSize0Div *A_BLOCK, aStride, aStride,        \
               aSize1Div);                                                                                         \
  MSMatrixSub(bSubPtr, bPtrList[1], bPtrList[0], aSize1Div *B_COUNT, aSize1Div *B_BLOCK, bStride, bStride,        \
               bSize0Div);                                                                                         \
  RecursionMatrixmultiply(aSubTensor, bSubTensor, CPtrList[3].get(), curRecD);                                     \
                                                                                                                   \
  MSMatrixSub(aSubPtr, aSubPtr, aPtrlist[0], aSize0Div *A_COUNT, aSize0Div *A_BLOCK, aSize0Div *A_BLOCK, aStride, \
               aSize1Div);                                                                                         \
  MSMatrixSub(bSubPtr, bPtrList[3], bSubPtr, aSize1Div *B_COUNT, aSize1Div *B_BLOCK, bStride, aSize1Div *B_BLOCK, \
               bSize0Div);                                                                                         \
  RecursionMatrixmultiply(aSubTensor, bSubTensor, CPtrList[1].get(), curRecD);                                     \
                                                                                                                   \
  MSMatrixSub(aSubPtr, aPtrlist[1], aSubPtr, aSize0Div *A_COUNT, aSize0Div *A_BLOCK, aStride, aSize0Div *A_BLOCK, \
               aSize1Div);                                                                                         \
  RecursionMatrixmultiply(aSubTensor, BPtrList[3].get(), CPtrList[0].get(), curRecD);                              \
  RecursionMatrixmultiply(APtrList[0].get(), BPtrList[0].get(), cSubTensor, curRecD);                              \
                                                                                                                   \
  MatrixMerge(cPtrList[0], cPtrList[1], cPtrList[2], cPtrList[3], aSubPtr, cStride, aSize0Div, bSize0Div);         \
  MSMatrixSub(bSubPtr, bSubPtr, bPtrList[2], aSize1Div *B_COUNT, aSize1Div *B_BLOCK, aSize1Div *B_BLOCK, bStride, \
               bSize0Div);                                                                                         \
  RecursionMatrixmultiply(APtrList[3].get(), bSubTensor, CPtrList[0].get(), curRecD);                              \
                                                                                                                   \
  MSMatrixSub(cPtrList[2], cPtrList[2], cPtrList[0], aCount, cStride, cStride, cStride, bSize0Div);               \
  RecursionMatrixmultiply(APtrList[1].get(), BPtrList[2].get(), CPtrList[0].get(), curRecD);                       \
  MSMatrixAdd(cPtrList[0], cPtrList[0], aSubPtr, aCount, cStride, cStride, aSize0Div *A_BLOCK, bSize0Div);

extern "C" {
void StrassenMergeCFunction(float *c11, float *c12, float *c21, float *c22, float *xAddr, size_t cStride, size_t eSub,
                            size_t hSub);
}

class MatrixMultiply {
 public:
  explicit MatrixMultiply(int maxRecursionDepth);
  ~MatrixMultiply();

  int doMatrixMultiplication(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix, bool bRec);

 private:
  int maxRecursionDepth = 0;

  Tensor *aSubTensor = nullptr;
  Tensor *bSubTensor = nullptr;
  Tensor *cSubTensor = nullptr;

  int CommonMatMalSingle(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix);
  int CommonMatMalByStep(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix);
  int RecursionMatrixmultiply(const Tensor *aMatrix, const Tensor *bMatrix, const Tensor *cMatrix, int curRecD);
  void InitSubTensor(int aSize0Div, int aSize1Div, int bSize0Sub);
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_MATRIX_MULTIPLICATION_H_
