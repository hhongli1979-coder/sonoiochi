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

#ifndef MINDSPORE_WINOGRAD_UTILS_H
#define MINDSPORE_WINOGRAD_UTILS_H

#include <stdio.h>
#include "tensor.h"

namespace mindspore {
namespace predict_c {
class WinogradUtils {
 public:
  using TransFunc = void (*)(const float *srcBlock, float *dstStart, size_t srcStep, size_t dstStep);
  static bool IfUseWinograd(const Conv2D *params);
  static int ChooseWinogradUnit(const OpDef *opdef, const Vector<Tensor *> &inputs,
                                const Vector<Tensor *> &outputs, int threadNumber);
  static TransFunc InputTransform(int k, int w);
  static TransFunc OutputTransform(int k, int h);
  static void MatrixG4x2(const Tensor *matrixG);
  static void MatrixGT2x4(const Tensor *matrixGT);
  static void MatrixG8x2(const Tensor *matrixG);
  static void MatrixGT2x8(const Tensor *matrixGT);
  static void MatrixG8x3(const Tensor *matrixG);
  static void MatrixGT3x8(const Tensor *matrixGT);
  static void MatrixG8x4(const Tensor *matrixG);
  static void MatrixGT4x8(const Tensor *matrixGT);
  static void MatrixG8x5(const Tensor *matrixG);
  static void MatrixGT5x8(const Tensor *matrixGT);
  static void MatrixG8x6(const Tensor *matrixG);
  static void MatrixGT6x8(const Tensor *matrixGT);
  static void MatrixG8x7(const Tensor *matrixG);
  static void MatrixGT7x8(const Tensor *matrixGT);
};
}  // namespace predict_c
}  // namespace mindspore
#endif  // MINDSPORE_WINOGRAD_UTILS_H
