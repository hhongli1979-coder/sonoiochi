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

#include "fullconnection.h"

void MS8x8Matmul(const float *a, const float *b, float *dst, const float *bias, int deep, float minf, float maxf) {
  for (int row = 0; row < 8; row++) {
    for (int col = 0; col < 8; col++) {
      int c_index = col * 8 + row;
      dst[c_index] = 0;
      for (int d = 0; d < deep; d++) {
        int a_index = d * 8 + row;
        int b_index = d * 8 + col;
        dst[c_index] += a[a_index] * b[b_index];
        if (row == 1 && col == 0) {
        }
      }
      dst[c_index] += bias[col];
      dst[c_index] = MSMIN(maxf, dst[c_index]);
      dst[c_index] = MSMAX(minf, dst[c_index]);
    }
  }
  return;
}

void RowMajor2Row8Major(float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd8 = c / 8;
      int cm8 = c % 8;
      dst_ptr[cd8 * 8 * row + r * 8 + cm8] = src[c];
    }
  }
  return;
}

void RowMajor2Col8Major(float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    int rd8 = r / 8;
    int rm8 = r % 8;
    for (int c = 0; c < col; c++) {
      dst_ptr[rd8 * col + c * 8 + rm8] = src_ptr[r * col + c];
    }
  }
  return;
}

void RowCol8x8Major2RowMajor(float *src_ptr, float *dst_ptr, int row, int col) {
  int col8 = UP_ROUND(col, 8);
  for (int r = 0; r < row; r++) {
    int rd8 = r / 8;
    int rm8 = r % 8;
    for (int c = 0; c < col; c++) {
      dst_ptr[r * col + c] = src_ptr[rd8 * col8 * 8 + c * 8 + rm8];
    }
  }
  return;
}

void fc(float *a_ptr, float *b_ptr, float *bias_ptr, float *dst_ptr, FullconnectionParameter *fc_param) {
  int row_8_ = fc_param->row_8_;
  int col_8_ = fc_param->col_8_;
  int deep = fc_param->deep_;

  for (int r = 0; r < row_8_; r += 8) {
    float *dst_r = dst_ptr + r * col_8_;
    const float *a = a_ptr + r * deep;
    for (int c = 0; c < col_8_; c += 8) {
      const float *bias = bias_ptr + c;
      const float *b = b_ptr + c * deep;
      float *dst = dst_r + c * 8;
      MS8x8Matmul(a, b, dst, bias, deep, fc_param->minf_, fc_param->maxf_);
    }
  }
  return;
}