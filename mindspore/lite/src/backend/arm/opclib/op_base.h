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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H_

#include <iostream>
#include "src/backend/arm/opclib/quantization/quantize.h"

#define C4NUM 4
#define C8NUM 8
#define BLOCK 4

#define MSMIN(x, y) ((x) < (y) ? (x) : (y))
#define MSMAX(x, y) ((x) > (y) ? (x) : (y))

#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define UP_ROUND(x, y) (((x) + (y) - (1)) / (y) * (y))
#define UP_ROUND_DIV(x, y) (x % y == 0 ? (x / y) : (x / y) + 1)
#define DOWN_DIV(x, y) (((x) - (y) + (1)) / (y))

#define MSVALID(left, x, right) (MSMIN((MSMAX(left, x)), right))

#define DIMENSION_INDEX_0 0
#define DIMENSION_INDEX_1 1
#define DIMENSION_INDEX_2 2
#define DIMENSION_INDEX_3 3
#define DIMENSION_4D 4

constexpr int kInputIndex = 0;
constexpr int kWeightIndex = 1;
constexpr int kBiasIndex = 2;
constexpr int kOutputIndex = 0;
constexpr int kNHWC_N = 0;
constexpr int kNHWC_H = 1;
constexpr int kNHWC_W = 2;
constexpr int kNHWC_C = 3;
constexpr int kInputSize1 = 2;
constexpr int kInputSize2 = 3;

struct OpParameter {
  char name_[100];
  int type_;
  int thread_num_;
};

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_OP_BASE_H_
