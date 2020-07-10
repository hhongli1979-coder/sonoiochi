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

bool CheckRecursion(int row, int col, int deep, int max_recursion, int cur_recursion) {
  if (cur_recursion >= max_recursion) {
    return false;
  }

  if (row % 2 != 0 || col % 2 != 0 || deep % 2 != 0) {
    return false;
  }

  int row2 = row / 2;
  int col2 = col / 2;
  int deep2 = deep / 2;

  float save_cost = row * col * deep * 2 + row * col - 7 * (row2 * col2 * deep2 * 2 - row2 * col2) -
                    4 * (row2 * deep2 * 3) - 4 * (deep2 * col2 * 3) - 7 * (row2 * col2 * 3);

  return (save_cost > 0.f);
}

void GemmMatMul(const float *a_ptr, const float *b_ptr, float *dst_ptr, int row, int col, int deep, int c_stride) {
  int deep4 = UP_ROUND(deep, 4);
  for (int r = 0; r < row; r += 8) {
    for (int c = 0; c < col; c += 8) {
      int real_row = MSMIN(8, row - r);
      int real_col = MSMIN(8, col - c);
      const float *a = a_ptr + r * deep4;
      const float *b = b_ptr + c * deep4;
      float *dst = dst_ptr + r * c_stride + c;
      switch (real_row) {
        case 8:
          IndirectGemmFp32_8x8(dst, a, b, NULL, 1, deep4, real_col, c_stride, 1, 0, 0, 0);
          break;
        default:
          IndirectGemmFp32_Comm(dst, a, b, deep4, real_row, real_col, c_stride);
          break;
      }
    }
  }
  return;
}

int RecursionMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
                    int max_recursion, int cur_recursion, float *a_host, float *b_host) {
  size_t row2 = matmul_param->row_ / 2;
  size_t deep2 = matmul_param->deep_ / 2;
  size_t col2 = matmul_param->col_ / 2;
  size_t a_stride = matmul_param->a_stride_;
  size_t b_stride = matmul_param->b_stride_;
  size_t c_stride = matmul_param->c_stride_;

  StrassenMatMulParameter *rec_matmul = new StrassenMatMulParameter();
  rec_matmul->row_ = row2;
  rec_matmul->deep_ = deep2;
  rec_matmul->col_ = col2;

  float *x_ptr, *y_ptr;
  x_ptr = (float *)malloc(row2 * MSMAX(deep2, col2) * sizeof(float));
  if (x_ptr == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_RECURSION_MALLOC;
  }
  y_ptr = (float *)malloc(col2 * deep2 * sizeof(float));
  if (y_ptr == nullptr) {
    return OPCLIB_ERRCODE_STRASSEN_RECURSION_MALLOC;
  };

  const float *a11 = a_ptr;
  const float *a12 = a_ptr + rec_matmul->deep_;
  const float *a21 = a_ptr + rec_matmul->row_ * matmul_param->a_stride_;
  const float *a22 = a_ptr + rec_matmul->row_ * matmul_param->a_stride_ + rec_matmul->deep_;
  const float *b11 = b_ptr;
  const float *b12 = b_ptr + rec_matmul->col_ * matmul_param->b_stride_;
  const float *b21 = b_ptr + rec_matmul->deep_;
  const float *b22 = b_ptr + rec_matmul->col_ * matmul_param->b_stride_ + rec_matmul->deep_;
  float *c11 = c_ptr;
  float *c12 = c_ptr + rec_matmul->col_;
  float *c21 = c_ptr + rec_matmul->row_ * matmul_param->c_stride_;
  float *c22 = c_ptr + rec_matmul->row_ * matmul_param->c_stride_ + rec_matmul->col_;

  /* S3 = A11 - A21 */
  MatrixSub(a11, a21, x_ptr, a_stride, a_stride, deep2, row2, deep2);

  /* T3 = B22 - B12 */
  MatrixSub(b22, b12, y_ptr, b_stride, b_stride, deep2, col2, deep2);

  /* P7 = S3T3 */
  rec_matmul->a_stride_ = deep2;
  rec_matmul->b_stride_ = deep2;
  rec_matmul->c_stride_ = c_stride;
  StrassenMatmul(x_ptr, y_ptr, c21, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* S1 = A21 + A22 */
  MatrixAdd(a21, a22, x_ptr, a_stride, a_stride, deep2, row2, deep2);

  /* T1 = B12 - B11 */
  MatrixSub(b12, b11, y_ptr, b_stride, b_stride, deep2, col2, deep2);

  /* P5 = S1T1 */
  StrassenMatmul(x_ptr, y_ptr, c22, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* S2 = S1 - A11 */
  MatrixSub(x_ptr, a11, x_ptr, deep2, a_stride, deep2, row2, deep2);

  /* T2 = B22 - T1 */
  MatrixSub(b22, y_ptr, y_ptr, b_stride, deep2, deep2, col2, deep2);

  /* P6 = S2T2 */
  StrassenMatmul(x_ptr, y_ptr, c12, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* S4 = A12 - S2 */
  MatrixSub(a12, x_ptr, x_ptr, a_stride, deep2, deep2, row2, deep2);

  /* P3 = S4B22 */
  rec_matmul->b_stride_ = b_stride;
  StrassenMatmul(x_ptr, b22, c11, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* P1 = A11B11 */
  rec_matmul->a_stride_ = a_stride;
  rec_matmul->c_stride_ = col2;
  StrassenMatmul(a11, b11, x_ptr, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* U2 = P1 + P6
     U3 = U2 + P7
     U4 = U2 + P5
     U7 = U3 + P5
     U5 = U4 + P3 */
  MatrixMultiAdd(c11, c12, c21, c22, x_ptr, c_stride, row2, col2);

  /* T4 = T2 - B21 */
  MatrixSub(y_ptr, b21, y_ptr, deep2, b_stride, deep2, col2, deep2);

  /* P4 = A22T4 */
  rec_matmul->b_stride_ = deep2;
  rec_matmul->c_stride_ = c_stride;
  StrassenMatmul(a22, y_ptr, c11, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* U6 = U3 - P4 */
  MatrixSub(c21, c11, c21, c_stride, c_stride, c_stride, row2, col2);

  /* P2 = A12B21 */
  rec_matmul->b_stride_ = b_stride;
  StrassenMatmul(a12, b21, c11, rec_matmul, max_recursion, cur_recursion + 1, a_host, b_host);

  /* U1 = P1 + P2 */
  MatrixAdd(x_ptr, c11, c11, col2, c_stride, c_stride, row2, col2);

  free(x_ptr);
  free(y_ptr);
  free(rec_matmul);
  return OPCLIB_OK;
}

int CommonMatMul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
                 float *a_host, float *b_host) {
  StrassenPackA(a_ptr, a_host, matmul_param->row_, matmul_param->deep_, matmul_param->a_stride_);
  StrassenPackB(b_ptr, b_host, matmul_param->deep_, matmul_param->col_, matmul_param->b_stride_);

  GemmMatMul(a_host, b_host, c_ptr, matmul_param->row_, matmul_param->col_, matmul_param->deep_,
             matmul_param->c_stride_);

  return OPCLIB_OK;
}

int StrassenMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, StrassenMatMulParameter *matmul_param,
                   int max_recursion, int cur_recursion, float *a_host, float *b_host) {
  if (CheckRecursion(matmul_param->row_, matmul_param->col_, matmul_param->deep_, cur_recursion, max_recursion)) {
    return RecursionMatmul(a_ptr, b_ptr, c_ptr, matmul_param, max_recursion, cur_recursion, a_host, b_host);
  }
  return CommonMatMul(a_ptr, b_ptr, c_ptr, matmul_param, a_host, b_host);
}
