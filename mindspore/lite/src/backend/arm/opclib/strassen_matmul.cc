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

#include "strassen_matmul.h"

bool CheckRecursion(int row, int col, int deep) {
  //  if (e <= FP32_MATMUL_STEP || (l % 2) != 0 || (h % 2) != 0) {
  //    return false;
  //  }
  //  int saveCost = 0;
  return false;
}

void GemmMatMul(const float *a_ptr, const float *b_ptr, float *dst_ptr, int row, int col, int deep, int c_stride) {
  int deep4 = UP_ROUND(deep, 4);
  for (int r = 0; r < row; r += 8) {
    for (int c = 0; c < col; c += 8) {
      int real_col = MSMIN(8, col - c);
      const float *a = a_ptr + r * deep4;
      const float *b = b_ptr + c * deep4;
      float *dst = dst_ptr + r * c_stride + c;
      IndirectGemmFp32_8x8(dst, a, b, NULL, 1, deep4, real_col, c_stride, 1, 0, 0, 0);
    }
  }
  return;
}

int InitRecMatMul(StrassenMatMulParameter *matmul, StrassenMatMulParameter *rec, float *x, float *y) {
  int row2 = matmul->row_ / 2;
  int deep2 = matmul->deep_ / 2;
  int col2 = matmul->col_ / 2;
  rec->row_ = row2;
  rec->deep_ = deep2;
  rec->col_ = col2;
  x = (float *)malloc(row2 * MSMAX(deep2, col2) * sizeof(float));
  if (x == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_RECURSION_MALLOC;
  }
  y = (float *)malloc(col2 * deep2 * sizeof(float));
  if (y == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_RECURSION_MALLOC;
  }
  return OPCLIB_OK;
}

int RecMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
              int max_recursion, int cur_recursion) {
  //  if (cur_recursion >= max_recursion || !CheckRecursion(matmul_param->row_, matmul_param->col_,
  //  matmul_param->deep_)) {
  //    return StrassenMatmul(a_ptr, b_ptr, c_ptr, matmul_param, 0, 0);
  //  }
  cur_recursion += 1;
  StrassenMatMulParameter *rec_matmul = new StrassenMatMulParameter();
  float *x_ptr, *y_ptr;
  InitRecMatMul(matmul_param, rec_matmul, x_ptr, y_ptr);

  free(x_ptr);
  free(y_ptr);
  free(rec_matmul);
  return OPCLIB_OK;
}

int CommonMatMul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param) {
  float *a_host, *b_host;
  int size = UP_ROUND(matmul_param->row_, FP32_MATMUL_STEP) * UP_ROUND(matmul_param->deep_, FP32_MATMUL_UINT);
  a_host = (float *)malloc(size * sizeof(float));
  if (a_host == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_MALLOC_A_HOST;
  }
  memset(a_host, 0, size * sizeof(float));
  size = UP_ROUND(matmul_param->deep_, FP32_MATMUL_UINT) * UP_ROUND(matmul_param->col_, FP32_MATMUL_STEP);
  b_host = (float *)malloc(size * sizeof(float));
  if (b_host == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_MALLOC_B_HOST;
  }
  memset(b_host, 0, size * sizeof(float));

  StrassenPackA(a_ptr, a_host, matmul_param->row_, matmul_param->deep_, matmul_param->a_stride_);
  StrassenPackB(b_ptr, b_host, matmul_param->deep_, matmul_param->col_, matmul_param->b_stride_);

  GemmMatMul(a_host, b_host, c_ptr, matmul_param->row_, matmul_param->col_, matmul_param->deep_,
             matmul_param->c_stride_);

  free(a_host);
  free(b_host);
  return OPCLIB_OK;
}

int StrassenMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
                   int max_recursion, int cur_recursion) {
  if (cur_recursion < max_recursion && CheckRecursion(matmul_param->row_, matmul_param->col_, matmul_param->deep_)) {
    return RecMatmul(a_ptr, b_ptr, c_ptr, matmul_param, cur_recursion, max_recursion);
  }
  return CommonMatMul(a_ptr, b_ptr, c_ptr, matmul_param);
}
