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

#include "strassen_matmul.h"

#ifdef ENABLE_ARM
extern "C" {
void IndirectGemm8x8(float *gemm_input, float *gemm_weight, float *gemm_output, const float *bias_data, int conv_depth,
                     int weight_stride, int output_offset);
}
#else
void IndirectGemm8x8(float *gemm_input, float *gemm_weight, float *gemm_output, const float *bias_data, int conv_depth,
                     int weight_stride, int output_offset) {}

#endif

bool CheckRecursion(int e, int l, int h) {
  if (e <= FP32_MATMUL_STEP || (l % 2) != 0 || (h % 2) != 0) {
    return false;
  }
  int saveCost = 0;
  return false;
}

void GemmMatMul(const float *gemm_a_ptr, const float *gemm_b_ptr, float *dst, const float *bias, const int e,
                const int l, const int h) {
  //  IndirectGemm8x8(gemm_a_ptr, gemm_b_ptr, dst, bias, 0, 0, 0);
  return;
}

void RecMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, const float *bias_ptr,
               MatMulParameter *matmul_param, int max_recursion, int cur_recursion) {
  int e = matmul_param->a_row_;
  int l = matmul_param->a_col_;
  int h = matmul_param->a_col_;

  if (cur_recursion >= max_recursion || !CheckRecursion) {
    return StrassenMatmul(a_ptr, b_ptr, c_ptr, bias_ptr, matmul_param, 0, 0);
  }

  int e2 = e / 2;
  int l2 = l / 2;
  int h2 = h / 2;

  cur_recursion += 1;
}

void CommonMatMul(const float *a_ptr, const float *b_ptr, float *c_ptr, const float *bias_ptr,
                  MatMulParameter *matmul_param) {
  float *a_host, *b_host, *c_host;
  int size = UP_ROUND(matmul_param->a_row_, FP32_MATMUL_STEP) * UP_ROUND(matmul_param->a_col_, FP32_MATMUL_UINT);
  a_host = (float *)malloc(size * sizeof(float));
  memset(a_host, 0, size * sizeof(float));
  size = UP_ROUND(matmul_param->b_row_, FP32_MATMUL_UINT) * UP_ROUND(matmul_param->b_col_, FP32_MATMUL_STEP);
  b_host = (float *)malloc(size * sizeof(float));
  memset(b_host, 0, size * sizeof(float));
  size = UP_ROUND(matmul_param->c_row_, FP32_MATMUL_STEP) * UP_ROUND(matmul_param->c_col_, FP32_MATMUL_STEP);
  c_host = (float *)malloc(size * sizeof(float));
  memset(c_host, 0, size * sizeof(float));

  StrassenPackA(a_ptr, a_host, matmul_param->a_row_, matmul_param->a_col_, matmul_param->a_stride_);
  StrassenPackB(b_ptr, b_host, matmul_param->b_row_, matmul_param->b_col_, matmul_param->a_stride_);

  GemmMatMul(a_host, b_ptr, c_host, bias_ptr, matmul_param->a_row_, matmul_param->b_row_, matmul_param->b_col_);

  StrassenUnPackC(c_host, c_ptr, matmul_param->c_row_, matmul_param->c_col_, matmul_param->c_stride_);
  free(a_host);
  free(c_host);
}

void StrassenMatmul(const float *a_ptr, const float *b_ptr, float *c_ptr, const float *bias_ptr,
                    MatMulParameter *matmul_param, int max_recursion, int cur_recursion) {
  int e = matmul_param->a_row_;
  int l = matmul_param->a_col_;
  int h = matmul_param->b_col_;
  if (CheckRecursion(e, l, h) && cur_recursion < max_recursion) {
    return RecMatmul(a_ptr, b_ptr, c_ptr, bias_ptr, matmul_param, cur_recursion, max_recursion);
  }
  return CommonMatMul(a_ptr, b_ptr, c_ptr, bias_ptr, matmul_param);
}
