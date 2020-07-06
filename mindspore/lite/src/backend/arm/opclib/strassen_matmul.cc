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

#ifdef ENABLE_ARM
extern "C" {
void IndirectGemmFp32_8x8(float *output, float *input, float *weight, const float *bias, size_t step, size_t ic4,
                          size_t oc8, size_t offset, size_t mode, size_t relu, size_t relu6);
}
#else
void IndirectGemmFp32_8x8(float *output, float *input, float *weight, const float *bias, size_t step, size_t ic4,
                          size_t oc8, size_t offset, size_t mode, size_t relu, size_t relu6) {
  //  for (int row = 0; row < 8; row++) {
  //    for (int col = 0; col < 8; col++) {
  //      int c_index = col * 8 + row;
  //      dst[c_index] = 0;
  //      for (int d = 0; d < deep; d++) {
  //        int a_index = d * 8 + row;
  //        int b_index = d * 8 + col;
  //        dst[c_index] += a[a_index] * b[b_index];
  //        if (row == 1 && col == 0) {
  //        }
  //      }
  //      dst[c_index] += bias[col];
  //      dst[c_index] = MSMIN(maxf, dst[c_index]);
  //      dst[c_index] = MSMAX(minf, dst[c_index]);
  //    }
  //  }
  return;
}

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
  {
    auto ptr = a_ptr;
    printf("%f %f %f %f , %f %f %f %f\n", ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);
  }
  {
    auto ptr = b_ptr;
    printf("%f %f %f %f , %f %f %f %f\n", ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);
  }
  {
    auto ptr = bias_ptr;
    printf("%f %f %f %f , %f %f %f %f\n", ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);
  }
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
