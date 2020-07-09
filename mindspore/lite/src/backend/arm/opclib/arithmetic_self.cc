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

#include <string.h>
#include <math.h>
#include "src/backend/arm/opclib/arithmetic_self.h"

// abs:
void ElementAbs(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = fabsf(input[i]);
  }
}

// cos:
void ElementCos(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = cosf(input[i]);
  }
}

// exp:  todo assembly
void ElementExp(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = expf(input[i]);
  }
}

// log:
void ElementLog(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = logf(input[i]);
  }
}

// Square
void ElementSquare(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = input[i] * input[i];
  }
}

// Sqrt
void ElementSqrt(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = sqrtf(input[i]);
  }
}

// rsqrt todo a/b if(b==0)
void ElementRsqrt(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = 1.f / sqrtf(input[i]);
  }
}

// sin:
void ElementSin(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = sinf(input[i]);
  }
}

// logical_not:
void ElementLogicalNot(float *input, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = (float)(!((bool)input[i]));
  }
}
