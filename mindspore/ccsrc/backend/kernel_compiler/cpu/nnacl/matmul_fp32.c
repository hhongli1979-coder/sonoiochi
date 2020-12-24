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

#include "backend/kernel_compiler/cpu/nnacl/matmul_fp32.h"

void RowMajor2ColMajor(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; ++r) {
    for (int c = 0; c < col; ++c) {
      dst_ptr[c * row + r] = src_ptr[r * col + c];
    }
  }
}

void RowMajor2Row4Major(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    const float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd4 = c / C4NUM;
      int cm4 = c % C4NUM;
      dst_ptr[cd4 * C4NUM * row + r * C4NUM + cm4] = src[c];
    }
  }
  return;
}

void RowMajor2Row6Major(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    const float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd6 = c / C6NUM;
      int cm6 = c % C6NUM;
      dst_ptr[cd6 * C6NUM * row + r * C6NUM + cm6] = src[c];
    }
  }
  return;
}

void RowMajor2Row8Major(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    const float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd8 = c / C8NUM;
      int cm8 = c % C8NUM;
      dst_ptr[cd8 * C8NUM * row + r * C8NUM + cm8] = src[c];
    }
  }
  return;
}

void RowMajor2Row12Major(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    const float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd12 = c / C12NUM;
      int cm12 = c % C12NUM;
      dst_ptr[cd12 * C12NUM * row + r * C12NUM + cm12] = src[c];
    }
  }
  return;
}

void RowMajor2Row16Major(const float *src_ptr, float *dst_ptr, int row, int col) {
  for (int r = 0; r < row; r++) {
    const float *src = src_ptr + r * col;
    for (int c = 0; c < col; c++) {
      int cd16 = c / C16NUM;
      int cm16 = c % C16NUM;
      dst_ptr[cd16 * C16NUM * row + r * C16NUM + cm16] = src[c];
    }
  }
  return;
}

void RowMajor2Col12Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row_up_12 = UP_ROUND(row, C12NUM);
  size_t row12 = row / C12NUM * C12NUM;
  size_t col4 = col / C4NUM * C4NUM;
  const float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row12; ri += C12NUM) {
    size_t ci = 0;
    for (; ci < col4; ci += C4NUM) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C12NUM;

      /* 12x4 row-major to col-major */
#ifdef ENABLE_ARM64
      size_t stride = col * sizeof(float);
      asm volatile(
        "mov x10, %[src_c]\n"
        "mov x11, %[dst_c]\n"

        "ld1 {v0.4s}, [x10], %[stride]\n"
        "ld1 {v1.4s}, [x10], %[stride]\n"
        "ld1 {v2.4s}, [x10], %[stride]\n"
        "ld1 {v3.4s}, [x10], %[stride]\n"

        "ld1 {v4.4s}, [x10], %[stride]\n"
        "ld1 {v5.4s}, [x10], %[stride]\n"
        "ld1 {v6.4s}, [x10], %[stride]\n"
        "ld1 {v7.4s}, [x10], %[stride]\n"

        "zip1 v12.4s, v0.4s, v1.4s\n"
        "zip2 v13.4s, v0.4s, v1.4s\n"
        "zip1 v14.4s, v2.4s, v3.4s\n"
        "zip2 v15.4s, v2.4s, v3.4s\n"

        "ld1 {v8.4s}, [x10], %[stride]\n"
        "ld1 {v9.4s}, [x10], %[stride]\n"
        "ld1 {v10.4s}, [x10], %[stride]\n"
        "ld1 {v11.4s}, [x10], %[stride]\n"

        "zip1 v16.4s, v4.4s, v5.4s\n"
        "zip2 v17.4s, v4.4s, v5.4s\n"
        "zip1 v18.4s, v6.4s, v7.4s\n"
        "zip2 v19.4s, v6.4s, v7.4s\n"

        "trn1 v20.2d, v12.2d, v14.2d\n"
        "trn2 v23.2d, v12.2d, v14.2d\n"
        "trn1 v26.2d, v13.2d, v15.2d\n"
        "trn2 v29.2d, v13.2d, v15.2d\n"

        "trn1 v21.2d, v16.2d, v18.2d\n"
        "trn2 v24.2d, v16.2d, v18.2d\n"
        "trn1 v27.2d, v17.2d, v19.2d\n"
        "trn2 v30.2d, v17.2d, v19.2d\n"

        "zip1 v12.4s, v8.4s, v9.4s\n"
        "zip2 v13.4s, v8.4s, v9.4s\n"
        "zip1 v14.4s, v10.4s, v11.4s\n"
        "zip2 v15.4s, v10.4s, v11.4s\n"

        "trn1 v22.2d, v12.2d, v14.2d\n"
        "trn2 v25.2d, v12.2d, v14.2d\n"
        "trn1 v28.2d, v13.2d, v15.2d\n"
        "trn2 v31.2d, v13.2d, v15.2d\n"

        "st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x11], #64\n"
        "st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x11], #64\n"
        "st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x11], #64\n"

        :
        : [ dst_c ] "r"(dst_c), [ src_c ] "r"(src_c), [ stride ] "r"(stride)
        : "x10", "x11", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
#elif ENABLE_ARM32
      size_t stride = col * sizeof(float);
      asm volatile(
        "mov r10, %[src_c]\n"
        "mov r12, %[dst_c]\n"

        "vld1.32 {q0}, [r10], %[stride]\n"
        "vld1.32 {q3}, [r10], %[stride]\n"
        "vld1.32 {q10}, [r10], %[stride]\n"
        "vld1.32 {q13}, [r10], %[stride]\n"

        "vtrn.32 d0, d6\n"
        "vtrn.32 d1, d7\n"
        "vtrn.32 d20, d26\n"
        "vtrn.32 d21, d27\n"

        "vld1.32 {q1}, [r10], %[stride]\n"
        "vld1.32 {q8}, [r10], %[stride]\n"
        "vld1.32 {q11}, [r10], %[stride]\n"
        "vld1.32 {q14}, [r10], %[stride]\n"

        "vswp d1, d20\n"
        "vswp d7, d26\n"

        "vld1.32 {q2}, [r10], %[stride]\n"
        "vld1.32 {q9}, [r10], %[stride]\n"
        "vld1.32 {q12}, [r10], %[stride]\n"
        "vld1.32 {q15}, [r10], %[stride]\n"

        "vtrn.32 d2, d16\n"
        "vtrn.32 d3, d17\n"
        "vtrn.32 d22, d28\n"
        "vtrn.32 d23, d29\n"

        "vswp d3, d22\n"
        "vswp d17, d28\n"

        "vtrn.32 d4, d18\n"
        "vtrn.32 d5, d19\n"
        "vtrn.32 d24, d30\n"
        "vtrn.32 d25, d31\n"

        "vswp d5, d24\n"
        "vswp d19, d30\n"

        "vst1.32 {q0, q1}, [r12]!\n"
        "vst1.32 {q2, q3}, [r12]!\n"
        "vst1.32 {q8, q9}, [r12]!\n"
        "vst1.32 {q10, q11}, [r12]!\n"
        "vst1.32 {q12, q13}, [r12]!\n"
        "vst1.32 {q14, q15}, [r12]!\n"

        :
        : [ dst_c ] "r"(dst_c), [ src_c ] "r"(src_c), [ stride ] "r"(stride)
        : "r10", "r12", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15");
#elif ENABLE_SSE
      __m128 src1 = _mm_loadu_ps(src_c);
      __m128 src2 = _mm_loadu_ps(src_c + col);
      __m128 src3 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src4 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src12L = _mm_unpacklo_ps(src1, src2);
      __m128 src12H = _mm_unpackhi_ps(src1, src2);
      __m128 src34L = _mm_unpacklo_ps(src3, src4);
      __m128 src34H = _mm_unpackhi_ps(src3, src4);

      __m128 dst0 = _mm_movelh_ps(src12L, src34L);
      __m128 dst3 = _mm_movehl_ps(src34L, src12L);
      __m128 dst6 = _mm_movelh_ps(src12H, src34H);
      __m128 dst9 = _mm_movehl_ps(src34H, src12H);

      __m128 src5 = _mm_loadu_ps(src_c);
      __m128 src6 = _mm_loadu_ps(src_c + col);
      __m128 src7 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src8 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src56L = _mm_unpacklo_ps(src5, src6);
      __m128 src56H = _mm_unpackhi_ps(src5, src6);
      __m128 src78L = _mm_unpacklo_ps(src7, src8);
      __m128 src78H = _mm_unpackhi_ps(src7, src8);
      __m128 dst1 = _mm_movelh_ps(src56L, src78L);
      __m128 dst4 = _mm_movehl_ps(src78L, src56L);
      __m128 dst7 = _mm_movelh_ps(src56H, src78H);
      __m128 dst10 = _mm_movehl_ps(src78H, src56H);

      __m128 src9 = _mm_loadu_ps(src_c);
      __m128 src10 = _mm_loadu_ps(src_c + col);
      __m128 src11 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src12 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src910L = _mm_unpacklo_ps(src9, src10);
      __m128 src910H = _mm_unpackhi_ps(src9, src10);
      __m128 src1112L = _mm_unpacklo_ps(src11, src12);
      __m128 src1112H = _mm_unpackhi_ps(src11, src12);
      __m128 dst2 = _mm_movelh_ps(src910L, src1112L);
      __m128 dst5 = _mm_movehl_ps(src1112L, src910L);
      __m128 dst8 = _mm_movelh_ps(src910H, src1112H);
      __m128 dst11 = _mm_movehl_ps(src1112H, src910H);

      _mm_storeu_ps(dst_c, dst0);
      _mm_storeu_ps(dst_c + 4, dst1);
      _mm_storeu_ps(dst_c + 8, dst2);
      _mm_storeu_ps(dst_c + 12, dst3);
      _mm_storeu_ps(dst_c + 16, dst4);
      _mm_storeu_ps(dst_c + 20, dst5);
      _mm_storeu_ps(dst_c + 24, dst6);
      _mm_storeu_ps(dst_c + 28, dst7);
      _mm_storeu_ps(dst_c + 32, dst8);
      _mm_storeu_ps(dst_c + 36, dst9);
      _mm_storeu_ps(dst_c + 40, dst10);
      _mm_storeu_ps(dst_c + 44, dst11);
#else
      for (int tr = 0; tr < C12NUM; tr++) {
        for (int tc = 0; tc < C4NUM; tc++) {
          dst_c[tc * C12NUM + tr] = src_c[tr * col + tc];
        }
      }
#endif
    }
    for (; ci < col; ci++) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C12NUM;
      for (size_t i = 0; i < C12NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C12NUM * col;
    dst_r += C12NUM * col;
  }

  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C12NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }

  for (; ri < row_up_12; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C12NUM] = 0;
    }
    dst_r += 1;
  }
  return;
}

void RowMajor2Col8Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row8 = row / C8NUM * C8NUM;
#ifdef ENABLE_ARM64
  size_t col_skip = col / C8NUM * C8NUM;
  int skip_size = C8NUM;
#else
  size_t col_skip = col / C4NUM * C4NUM;
  int skip_size = C4NUM;
#endif
  const float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row8; ri += C8NUM) {
    size_t ci = 0;
    for (; ci < col_skip; ci += skip_size) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C8NUM;

#ifdef ENABLE_ARM64
      /* 8x8 row-major to col-major */
      size_t stride = col * sizeof(float);
      asm volatile(
        "mov x10, %[src_c]\n"
        "mov x11, %[dst_c]\n"

        "ld1 {v0.4s, v1.4s}, [x10], %[stride]\n"
        "ld1 {v2.4s, v3.4s}, [x10], %[stride]\n"
        "ld1 {v4.4s, v5.4s}, [x10], %[stride]\n"
        "ld1 {v6.4s, v7.4s}, [x10], %[stride]\n"

        "zip1 v8.4s, v0.4s, v2.4s\n"
        "zip2 v9.4s, v0.4s, v2.4s\n"
        "zip1 v10.4s, v4.4s, v6.4s\n"
        "zip2 v11.4s, v4.4s, v6.4s\n"

        "ld1 {v16.4s, v17.4s}, [x10], %[stride]\n"
        "ld1 {v18.4s, v19.4s}, [x10], %[stride]\n"
        "ld1 {v20.4s, v21.4s}, [x10], %[stride]\n"
        "ld1 {v22.4s, v23.4s}, [x10], %[stride]\n"

        "zip1 v12.4s, v1.4s, v3.4s\n"
        "zip2 v13.4s, v1.4s, v3.4s\n"
        "zip1 v14.4s, v5.4s, v7.4s\n"
        "zip2 v15.4s, v5.4s, v7.4s\n"

        "trn1 v0.2d, v8.2d, v10.2d\n"
        "trn2 v1.2d, v8.2d, v10.2d\n"
        "trn1 v2.2d, v9.2d, v11.2d\n"
        "trn2 v3.2d, v9.2d, v11.2d\n"

        "zip1 v24.4s, v16.4s, v18.4s\n"
        "zip2 v25.4s, v16.4s, v18.4s\n"
        "zip1 v26.4s, v20.4s, v22.4s\n"
        "zip2 v27.4s, v20.4s, v22.4s\n"

        "trn1 v4.2d, v12.2d, v14.2d\n"
        "trn2 v5.2d, v12.2d, v14.2d\n"
        "trn1 v6.2d, v13.2d, v15.2d\n"
        "trn2 v7.2d, v13.2d, v15.2d\n"

        "zip1 v28.4s, v17.4s, v19.4s\n"
        "zip2 v29.4s, v17.4s, v19.4s\n"
        "zip1 v30.4s, v21.4s, v23.4s\n"
        "zip2 v31.4s, v21.4s, v23.4s\n"

        "trn1 v16.2d, v24.2d, v26.2d\n"
        "trn2 v17.2d, v24.2d, v26.2d\n"
        "trn1 v18.2d, v25.2d, v27.2d\n"
        "trn2 v19.2d, v25.2d, v27.2d\n"

        "trn1 v20.2d, v28.2d, v30.2d\n"
        "trn2 v21.2d, v28.2d, v30.2d\n"
        "trn1 v22.2d, v29.2d, v31.2d\n"
        "trn2 v23.2d, v29.2d, v31.2d\n"

        "st1 {v0.4s}, [x11], #16\n"
        "st1 {v16.4s}, [x11], #16\n"
        "st1 {v1.4s}, [x11], #16\n"
        "st1 {v17.4s}, [x11], #16\n"
        "st1 {v2.4s}, [x11], #16\n"
        "st1 {v18.4s}, [x11], #16\n"
        "st1 {v3.4s}, [x11], #16\n"
        "st1 {v19.4s}, [x11], #16\n"
        "st1 {v4.4s}, [x11], #16\n"
        "st1 {v20.4s}, [x11], #16\n"
        "st1 {v5.4s}, [x11], #16\n"
        "st1 {v21.4s}, [x11], #16\n"
        "st1 {v6.4s}, [x11], #16\n"
        "st1 {v22.4s}, [x11], #16\n"
        "st1 {v7.4s}, [x11], #16\n"
        "st1 {v23.4s}, [x11], #16\n"

        :
        : [ dst_c ] "r"(dst_c), [ src_c ] "r"(src_c), [ stride ] "r"(stride)
        : "x10", "x11", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31");
#elif ENABLE_ARM32
      /* 8x4 row-major to col-major */
      size_t stride = col * sizeof(float);
      asm volatile(
        "mov r10, %[src_c]\n"
        "mov r11, %[dst_c]\n"

        "vld1.32 {q0}, [r10], %[stride]\n"
        "vld1.32 {q2}, [r10], %[stride]\n"
        "vld1.32 {q4}, [r10], %[stride]\n"
        "vld1.32 {q6}, [r10], %[stride]\n"

        "vtrn.32 d0, d4\n"
        "vtrn.32 d1, d5\n"
        "vtrn.32 d8, d12\n"
        "vtrn.32 d9, d13\n"

        "vld1.32 {q1}, [r10], %[stride]\n"
        "vld1.32 {q3}, [r10], %[stride]\n"
        "vld1.32 {q5}, [r10], %[stride]\n"
        "vld1.32 {q7}, [r10], %[stride]\n"

        "vswp d1, d8\n"
        "vswp d5, d12\n"

        "vtrn.32 d2, d6\n"
        "vtrn.32 d3, d7\n"
        "vtrn.32 d10, d14\n"
        "vtrn.32 d11, d15\n"

        "vswp d3, d10\n"
        "vswp d7, d14\n"

        "vst1.32 {q0, q1}, [r11]!\n"
        "vst1.32 {q2, q3}, [r11]!\n"
        "vst1.32 {q4, q5}, [r11]!\n"
        "vst1.32 {q6, q7}, [r11]!\n"

        :
        : [ dst_c ] "r"(dst_c), [ src_c ] "r"(src_c), [ stride ] "r"(stride)
        : "r10", "r11", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7");
#elif ENABLE_SSE
      /* 8x4 row-major to col-major */
      __m128 src1 = _mm_loadu_ps(src_c);
      __m128 src2 = _mm_loadu_ps(src_c + col);
      __m128 src3 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src4 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src12L = _mm_unpacklo_ps(src1, src2);  // x5
      __m128 src12H = _mm_unpackhi_ps(src1, src2);  // x1
      __m128 src34L = _mm_unpacklo_ps(src3, src4);  // x
      __m128 src34H = _mm_unpackhi_ps(src3, src4);
      _mm_storeu_ps(dst_c, _mm_movelh_ps(src12L, src34L));
      _mm_storeu_ps(dst_c + 8, _mm_movehl_ps(src34L, src12L));
      _mm_storeu_ps(dst_c + 16, _mm_movelh_ps(src12H, src34H));
      _mm_storeu_ps(dst_c + 24, _mm_movehl_ps(src34H, src12H));

      __m128 src5 = _mm_loadu_ps(src_c);
      __m128 src6 = _mm_loadu_ps(src_c + col);
      __m128 src7 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src8 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src56L = _mm_unpacklo_ps(src5, src6);
      __m128 src56H = _mm_unpackhi_ps(src5, src6);
      __m128 src78L = _mm_unpacklo_ps(src7, src8);
      __m128 src78H = _mm_unpackhi_ps(src7, src8);
      _mm_storeu_ps(dst_c + 4, _mm_movelh_ps(src56L, src78L));
      _mm_storeu_ps(dst_c + 12, _mm_movehl_ps(src78L, src56L));
      _mm_storeu_ps(dst_c + 20, _mm_movelh_ps(src56H, src78H));
      _mm_storeu_ps(dst_c + 28, _mm_movehl_ps(src78H, src56H));
#else
      for (int tr = 0; tr < 8; tr++) {
        for (int tc = 0; tc < 4; tc++) {
          dst_c[tc * 8 + tr] = src_c[tr * col + tc];
        }
      }
#endif
    }
    for (; ci < col; ci++) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C8NUM;
      for (size_t i = 0; i < C8NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C8NUM * col;
    dst_r += C8NUM * col;
  }
  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C8NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }
  return;
}

void RowMajor2Col16Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row16 = row / C16NUM * C16NUM;
  size_t col_skip = col / C4NUM * C4NUM;
  int skip_size = C4NUM;
  const float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row16; ri += C16NUM) {
    size_t ci = 0;
    for (; ci < col_skip; ci += skip_size) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C16NUM;
      for (int tr = 0; tr < C16NUM; tr++) {
        for (int tc = 0; tc < C4NUM; tc++) {
          dst_c[tc * C16NUM + tr] = src_c[tr * col + tc];
        }
      }
    }
    for (; ci < col; ci++) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C16NUM;
      for (size_t i = 0; i < C16NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C16NUM * col;
    dst_r += C16NUM * col;
  }
  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C16NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }
  return;
}

#if 0
void RowMajor2Col16Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row_up_4 = (row + C4NUM - 1)/ C4NUM;
  size_t row16 = row / C16NUM * C16NUM;
  size_t col8 = col / C8NUM * C8NUM;
  size_t col4 = col / C4NUM * C4NUM;

  float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row16; ri += C16NUM) {
    size_t ci = 0;
    for (; ci < col8; ci += C8NUM) {
      float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C16NUM;

      /* 16x8 row-major to col-major */
      __m256 r0, r1, r2, r3, r4, r5, r6, r7;
      __m256 t0, t1, t2, t3, t4, t5, t6, t7;

      r0 = _mm256_loadu_ps(src_c);
      r1 = _mm256_loadu_ps(src_c + col);
      r2 = _mm256_loadu_ps(src_c + 2 * col);
      r3 = _mm256_loadu_ps(src_c + 3 * col);
      r4 = _mm256_loadu_ps(src_c + 4 * col);
      r5 = _mm256_loadu_ps(src_c + 5 * col);
      r6 = _mm256_loadu_ps(src_c + 6 * col);
      r7 = _mm256_loadu_ps(src_c + 7 * col);

      t0 = _mm256_unpacklo_ps(r0, r1);
      t1 = _mm256_unpackhi_ps(r0, r1);
      t2 = _mm256_unpacklo_ps(r2, r3);
      t3 = _mm256_unpackhi_ps(r2, r3);
      t4 = _mm256_unpacklo_ps(r4, r5);
      t5 = _mm256_unpackhi_ps(r4, r5);
      t6 = _mm256_unpacklo_ps(r6, r7);
      t7 = _mm256_unpackhi_ps(r6, r7);

      r0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      r1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      r2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      r3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      r4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      r5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      r6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      r7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

      t0 = _mm256_permute2f128_ps(r0, r4, 0x20);
      t1 = _mm256_permute2f128_ps(r1, r5, 0x20);
      t2 = _mm256_permute2f128_ps(r2, r6, 0x20);
      t3 = _mm256_permute2f128_ps(r3, r7, 0x20);
      t4 = _mm256_permute2f128_ps(r0, r4, 0x31);
      t5 = _mm256_permute2f128_ps(r1, r5, 0x31);
      t6 = _mm256_permute2f128_ps(r2, r6, 0x31);
      t7 = _mm256_permute2f128_ps(r3, r7, 0x31);

      _mm256_storeu_ps(dst_c, t0);
      _mm256_storeu_ps(dst_c + 1 * C16NUM, t1);
      _mm256_storeu_ps(dst_c + 2 * C16NUM, t2);
      _mm256_storeu_ps(dst_c + 3 * C16NUM, t3);
      _mm256_storeu_ps(dst_c + 4 * C16NUM, t4);
      _mm256_storeu_ps(dst_c + 5 * C16NUM, t5);
      _mm256_storeu_ps(dst_c + 6 * C16NUM, t6);
      _mm256_storeu_ps(dst_c + 7 * C16NUM, t7);

      __m256 r8, r9, r10, r11, r12, r13, r14, r15;
      __m256 t8, t9, t10, t11, t12, t13, t14, t15;
      r8 = _mm256_loadu_ps(src_c + 8 * col);
      r9 = _mm256_loadu_ps(src_c + 9 * col);
      r10 = _mm256_loadu_ps(src_c + 10 * col);
      r11 = _mm256_loadu_ps(src_c + 11 * col);
      r12 = _mm256_loadu_ps(src_c + 12 * col);
      r13 = _mm256_loadu_ps(src_c + 13 * col);
      r14 = _mm256_loadu_ps(src_c + 14 * col);
      r15 = _mm256_loadu_ps(src_c + 15 * col);

      t8 = _mm256_unpacklo_ps(r8, r9);
      t9 = _mm256_unpackhi_ps(r8, r9);
      t10 = _mm256_unpacklo_ps(r10, r11);
      t11 = _mm256_unpackhi_ps(r10, r11);
      t12 = _mm256_unpacklo_ps(r12, r13);
      t13 = _mm256_unpackhi_ps(r12, r13);
      t14 = _mm256_unpacklo_ps(r14, r15);
      t15 = _mm256_unpackhi_ps(r14, r15);

      r8 = _mm256_shuffle_ps(t8, t10, _MM_SHUFFLE(1, 0, 1, 0));
      r9 = _mm256_shuffle_ps(t8, t10, _MM_SHUFFLE(3, 2, 3, 2));
      r10 = _mm256_shuffle_ps(t9, t11, _MM_SHUFFLE(1, 0, 1, 0));
      r11 = _mm256_shuffle_ps(t9, t11, _MM_SHUFFLE(3, 2, 3, 2));
      r12 = _mm256_shuffle_ps(t12, t14, _MM_SHUFFLE(1, 0, 1, 0));
      r13 = _mm256_shuffle_ps(t12, t14, _MM_SHUFFLE(3, 2, 3, 2));
      r14 = _mm256_shuffle_ps(t13, t15, _MM_SHUFFLE(1, 0, 1, 0));
      r15 = _mm256_shuffle_ps(t13, t15, _MM_SHUFFLE(3, 2, 3, 2));

      t8 = _mm256_permute2f128_ps(r8, r12, 0x20);
      t9 = _mm256_permute2f128_ps(r9, r13, 0x20);
      t10 = _mm256_permute2f128_ps(r10, r14, 0x20);
      t11 = _mm256_permute2f128_ps(r11, r15, 0x20);
      t12 = _mm256_permute2f128_ps(r8, r12, 0x31);
      t13 = _mm256_permute2f128_ps(r9, r13, 0x31);
      t14 = _mm256_permute2f128_ps(r10, r14, 0x31);
      t15 = _mm256_permute2f128_ps(r11, r15, 0x31);

      _mm256_storeu_ps(dst_c + 8, t8);
      _mm256_storeu_ps(dst_c + 1 * C16NUM + 8, t9);
      _mm256_storeu_ps(dst_c + 2 * C16NUM + 8, t10);
      _mm256_storeu_ps(dst_c + 3 * C16NUM + 8, t11);
      _mm256_storeu_ps(dst_c + 4 * C16NUM + 8, t12);
      _mm256_storeu_ps(dst_c + 5 * C16NUM + 8, t13);
      _mm256_storeu_ps(dst_c + 6 * C16NUM + 8, t14);
      _mm256_storeu_ps(dst_c + 7 * C16NUM + 8, t15);
    }

    /* 16 x 4 row-major to col-major */
    for (; ci < col4; ci += C4NUM) {
      float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C16NUM;

      __m128 r0 , r1, r2, r3, r4, r5, r6, r7;
      __m128 t0, t1, t2, t3, t4, t5, t6, t7;

      r0 = _mm_loadu_ps(src_c);
      r1 = _mm_loadu_ps(src_c + col);
      r2 = _mm_loadu_ps(src_c + 2 * col);
      r3 = _mm_loadu_ps(src_c + 3 * col);
      t0 = _mm_unpacklo_ps(r0, r1);
      t1 = _mm_unpackhi_ps(r0, r1);
      t2 = _mm_unpacklo_ps(r2, r3);
      t3 = _mm_unpackhi_ps(r2, r3);
      r0 = _mm_movelh_ps(t0, t2);
      r1 = _mm_movehl_ps(t2, t0);
      r2 = _mm_movelh_ps(t1, t3);
      r3 = _mm_movehl_ps(t3, t1);
      _mm_storeu_ps(dst_c, r0);
      _mm_storeu_ps(dst_c + C16NUM, r1);
      _mm_storeu_ps(dst_c + 2 * C16NUM, r2);
      _mm_storeu_ps(dst_c + 3 * C16NUM, r3);

      r4 = _mm_loadu_ps(src_c + 4 * col);
      r5 = _mm_loadu_ps(src_c + 5 * col);
      r6 = _mm_loadu_ps(src_c + 6 * col);
      r7 = _mm_loadu_ps(src_c + 7 * col);
      t4 = _mm_unpacklo_ps(r4, r5);
      t5 = _mm_unpackhi_ps(r4, r5);
      t6 = _mm_unpacklo_ps(r6, r7);
      t7 = _mm_unpackhi_ps(r6, r7);
      r4 = _mm_movelh_ps(t4, t6);
      r5 = _mm_movehl_ps(t4, t6);
      r6 = _mm_movelh_ps(t5, t7);
      r7 = _mm_movehl_ps(t5, t7);
      _mm_storeu_ps(dst_c + 4, r4);
      _mm_storeu_ps(dst_c + C16NUM + 4, r5);
      _mm_storeu_ps(dst_c + 2 * C16NUM + 4, r6);
      _mm_storeu_ps(dst_c + 3 * C16NUM + 4, r7);

      r0 = _mm_loadu_ps(src_c + 8 * col);
      r1 = _mm_loadu_ps(src_c + 9 * col);
      r2 = _mm_loadu_ps(src_c + 10 * col);
      r3 = _mm_loadu_ps(src_c + 11 * col);
      t0 = _mm_unpacklo_ps(r0, r1);
      t1 = _mm_unpackhi_ps(r0, r1);
      t2 = _mm_unpacklo_ps(r2, r3);
      t3 = _mm_unpackhi_ps(r2, r3);
      r0 = _mm_movelh_ps(t0, t2);
      r1 = _mm_movehl_ps(t2, t0);
      r2 = _mm_movelh_ps(t1, t3);
      r3 = _mm_movehl_ps(t3, t1);
      _mm_storeu_ps(dst_c + 8, r0);
      _mm_storeu_ps(dst_c + C16NUM + 8, r1);
      _mm_storeu_ps(dst_c + 2 * C16NUM + 8, r2);
      _mm_storeu_ps(dst_c + 3 * C16NUM + 8, r3);

      r4 = _mm_loadu_ps(src_c + 12 * col);
      r5 = _mm_loadu_ps(src_c + 13 * col);
      r6 = _mm_loadu_ps(src_c + 14 * col);
      r7 = _mm_loadu_ps(src_c + 15 * col);
      t4 = _mm_unpacklo_ps(r4, r5);
      t5 = _mm_unpackhi_ps(r4, r5);
      t6 = _mm_unpacklo_ps(r6, r7);
      t7 = _mm_unpackhi_ps(r6, r7);
      r4 = _mm_movelh_ps(t4, t6);
      r5 = _mm_movehl_ps(t4, t6);
      r6 = _mm_movelh_ps(t5, t7);
      r7 = _mm_movehl_ps(t5, t7);
      _mm_storeu_ps(dst_c + 12, r4);
      _mm_storeu_ps(dst_c + C16NUM + 12, r5);
      _mm_storeu_ps(dst_c + 2 * C16NUM + 12, r6);
      _mm_storeu_ps(dst_c + 3 * C16NUM + 12, r7);
    }

    // remain
    for (; ci < col; ci++) {
      float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C16NUM;
      for (size_t i = 0; i < C16NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C16NUM * col;
    dst_r += C16NUM * col;
  }

  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C16NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }
  // default 4 alignment
  for (; ri < row_up_4; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C16NUM] = 0;
    }
    dst_r += 1;
  }
  return;
}
#endif

void RowMajor2Col6Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t totalRow = UP_ROUND(row, C6NUM);
  size_t row6 = row / C6NUM * C6NUM;
  size_t col8 = col / C8NUM * C8NUM;
  const float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row6; ri += C6NUM) {
    size_t ci = 0;
    for (; ci < col8; ci += C8NUM) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C6NUM;

      /* 6x8 row-major to col-major */
//#ifdef ENABLE_AVX
      __m256 src0 = _mm256_loadu_ps(src_c);
      __m256 src1 = _mm256_loadu_ps(src_c + col);
      __m256 src2 = _mm256_loadu_ps(src_c + 2 * col);
      __m256 src3 = _mm256_loadu_ps(src_c + 3 * col);
      __m256 src4 = _mm256_loadu_ps(src_c + 4 * col);
      __m256 src5 = _mm256_loadu_ps(src_c + 5 * col);
      __m256 trans0 = _mm256_unpacklo_ps(src0, src1);
      __m256 trans1 = _mm256_unpacklo_ps(src2, src3);
      __m256 trans2 = _mm256_unpacklo_ps(src4, src5);
      __m256 trans3 = _mm256_unpackhi_ps(src0, src1);
      __m256 trans4 = _mm256_unpackhi_ps(src2, src3);
      __m256 trans5 = _mm256_unpackhi_ps(src4, src5);
      __m128 lo0 = _mm256_castps256_ps128(trans0);
      __m128 lo1 = _mm256_castps256_ps128(trans1);
      __m128 lo2 = _mm256_castps256_ps128(trans2);
      __m128 lo3 = _mm256_castps256_ps128(trans3);
      __m128 lo4 = _mm256_castps256_ps128(trans4);
      __m128 lo5 = _mm256_castps256_ps128(trans5);
      __m128 hi0 = _mm256_extractf128_ps(trans0, 1);
      __m128 hi1 = _mm256_extractf128_ps(trans1, 1);
      __m128 hi2 = _mm256_extractf128_ps(trans2, 1);
      __m128 hi3 = _mm256_extractf128_ps(trans3, 1);
      __m128 hi4 = _mm256_extractf128_ps(trans4, 1);
      __m128 hi5 = _mm256_extractf128_ps(trans5, 1);
      __m128 res0 = _mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(1, 0, 1, 0));
      __m128 res1 = _mm_shuffle_ps(lo2, lo0, _MM_SHUFFLE(3, 2, 1, 0));
      __m128 res2 = _mm_shuffle_ps(lo1, lo2, _MM_SHUFFLE(3, 2, 3, 2));
      __m128 res3 = _mm_shuffle_ps(lo3, lo4, _MM_SHUFFLE(1, 0, 1, 0));
      __m128 res4 = _mm_shuffle_ps(lo5, lo3, _MM_SHUFFLE(3, 2, 1, 0));
      __m128 res5 = _mm_shuffle_ps(lo4, lo5, _MM_SHUFFLE(3, 2, 3, 2));
      __m128 res6 = _mm_shuffle_ps(hi0, hi1, _MM_SHUFFLE(1, 0, 1, 0));
      __m128 res7 = _mm_shuffle_ps(hi2, hi0, _MM_SHUFFLE(3, 2, 1, 0));
      __m128 res8 = _mm_shuffle_ps(hi1, hi2, _MM_SHUFFLE(3, 2, 3, 2));
      __m128 res9 = _mm_shuffle_ps(hi3, hi4, _MM_SHUFFLE(1, 0, 1, 0));
      __m128 res10 = _mm_shuffle_ps(hi5, hi3, _MM_SHUFFLE(3, 2, 1, 0));
      __m128 res11 = _mm_shuffle_ps(hi4, hi5, _MM_SHUFFLE(3, 2, 3, 2));
      _mm_storeu_ps(dst_c, res0);
      _mm_storeu_ps(dst_c + 4, res1);
      _mm_storeu_ps(dst_c + 8, res2);
      _mm_storeu_ps(dst_c + 12, res3);
      _mm_storeu_ps(dst_c + 16, res4);
      _mm_storeu_ps(dst_c + 20, res5);
      _mm_storeu_ps(dst_c + 24, res6);
      _mm_storeu_ps(dst_c + 28, res7);
      _mm_storeu_ps(dst_c + 32, res8);
      _mm_storeu_ps(dst_c + 36, res9);
      _mm_storeu_ps(dst_c + 40, res10);
      _mm_storeu_ps(dst_c + 44, res11);
//#else
//      for (int tr = 0; tr < C6NUM; tr++) {
//        for (int tc = 0; tc < C8NUM; tc++) {
//          dst_c[tc * C6NUM + tr] = src_c[tr * col + tc];
//        }
//      }
//#endif
    }
    for (; ci < col; ci++) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C6NUM;
      for (size_t i = 0; i < C6NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C6NUM * col;
    dst_r += C6NUM * col;
  }

  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C6NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }

  for (; ri < totalRow; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C6NUM] = 0;
    }
    dst_r += 1;
  }
  return;
}

void RowMajor2Col4Major(const float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row8 = row / C4NUM * C4NUM;
  size_t col4 = col / C4NUM * C4NUM;
  const float *src_r = src_ptr;
  float *dst_r = dst_ptr;

  size_t ri = 0;
  for (; ri < row8; ri += C4NUM) {
    size_t ci = 0;
    for (; ci < col4; ci += C4NUM) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C4NUM;

      /* 4x4 row-major to col-major */
#ifdef ENABLE_ARM32
      size_t stride = col * 4;
      asm volatile(
        "mov r10, %[src_c]\n"
        "mov r12, %[dst_c]\n"

        "vld1.32 {q0}, [r10], %[stride]\n"
        "vld1.32 {q1}, [r10], %[stride]\n"
        "vld1.32 {q2}, [r10], %[stride]\n"
        "vld1.32 {q3}, [r10], %[stride]\n"

        "vtrn.32 d0, d2\n"
        "vtrn.32 d1, d3\n"
        "vtrn.32 d4, d6\n"
        "vtrn.32 d5, d7\n"

        "vswp d1, d4\n"
        "vswp d3, d6\n"

        "vst1.32 {q0}, [r12]!\n"
        "vst1.32 {q1}, [r12]!\n"
        "vst1.32 {q2}, [r12]!\n"
        "vst1.32 {q3}, [r12]!\n"

        :
        : [ dst_c ] "r"(dst_c), [ src_c ] "r"(src_c), [ stride ] "r"(stride)
        : "r10", "r12", "q0", "q1", "q2", "q3");
#elif ENABLE_SSE
      __m128 src1 = _mm_loadu_ps(src_c);
      __m128 src2 = _mm_loadu_ps(src_c + col);
      __m128 src3 = _mm_loadu_ps(src_c + 2 * col);
      __m128 src4 = _mm_loadu_ps(src_c + 3 * col);
      src_c += 4 * col;
      __m128 src12L = _mm_unpacklo_ps(src1, src2);
      __m128 src12H = _mm_unpackhi_ps(src1, src2);
      __m128 src34L = _mm_unpacklo_ps(src3, src4);
      __m128 src34H = _mm_unpackhi_ps(src3, src4);

      __m128 dst0 = _mm_movelh_ps(src12L, src34L);
      __m128 dst1 = _mm_movehl_ps(src34L, src12L);
      __m128 dst2 = _mm_movelh_ps(src12H, src34H);
      __m128 dst3 = _mm_movehl_ps(src34H, src12H);

      _mm_storeu_ps(dst_c, dst0);
      _mm_storeu_ps(dst_c + 4, dst1);
      _mm_storeu_ps(dst_c + 8, dst2);
      _mm_storeu_ps(dst_c + 12, dst3);
#else
      for (int tr = 0; tr < C4NUM; tr++) {
        for (int tc = 0; tc < C4NUM; tc++) {
          dst_c[tc * C4NUM + tr] = src_c[tr * col + tc];
        }
      }
#endif
    }
    for (; ci < col; ci++) {
      const float *src_c = src_r + ci;
      float *dst_c = dst_r + ci * C4NUM;
      for (size_t i = 0; i < C4NUM; i++) {
        dst_c[i] = src_c[i * col];
      }
    }
    src_r += C4NUM * col;
    dst_r += C4NUM * col;
  }
  for (; ri < row; ri++) {
    for (size_t i = 0; i < col; i++) {
      dst_r[i * C4NUM] = src_r[i];
    }
    src_r += col;
    dst_r += 1;
  }
  return;
}

void MatMul12x8(const float *a, const float *b, float *dst, const float *bias, ActType act_type, int deep, int row,
                int col, int stride, int out_type) {
  if (out_type == OutType_Nhwc) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int r12div = r / 12, r12mod = r % 12;
        int c8div = c / 8, c8mod = c % 8;
        size_t ci = r * stride + c;
        float value = 0;
        for (int d = 0; d < deep; d++) {
          size_t ai = r12div * deep * 12 + d * 12 + r12mod;
          size_t bi = c8div * deep * 8 + d * 8 + c8mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[c];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  } else if (out_type == OutType_C8) {
    int col_8 = UP_ROUND(col, C8NUM);
    int row_12 = UP_ROUND(row, C12NUM);
    for (int r = 0; r < row_12; r++) {
      for (int c = 0; c < col_8; c++) {
        int r12div = r / C12NUM, r12mod = r % C12NUM;
        int c8div = c / C8NUM, c8mod = c % C8NUM;
        size_t ci = (c8div * C8NUM * row_12 + r * C8NUM + c8mod);
        float value = 0;
        for (int d = 0; d < deep; d++) {
          size_t ai = r12div * deep * C12NUM + d * C12NUM + r12mod;
          size_t bi = c8div * deep * C8NUM + d * C8NUM + c8mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[c];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  } else {
    for (int i = 0; i < row; ++i) {
      int src_r_offset = i;
      int dst_r_offset = i * col * stride;
      for (int j = 0; j < col; ++j) {
        int c8div = j / 8, c8mod = j % 8;
        size_t ci = dst_r_offset + c8div * 8 * stride + c8mod;
        float value = 0;
        for (int d = 0; d < deep; ++d) {
          size_t ai = src_r_offset + d * C12NUM;
          size_t bi = c8div * deep * 8 + d * 8 + c8mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[j];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  }
  return;
}

void MatMul6x16(const float *a, const float *b, float *dst, const float *bias, ActType act_type, int deep, int row,
                int col, int stride, int out_type) {
  if (out_type == OutType_Nhwc) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int r6div = r / C6NUM, r6mod = r % C6NUM;
        int c16div = c / C16NUM, c16mod = c % C16NUM;
        size_t ci = r * stride + c;
        float value = 0;
        for (int d = 0; d < deep; d++) {
          size_t ai = r6div * deep * C6NUM + d * C6NUM + r6mod;
          size_t bi = c16div * deep * C16NUM + d * C16NUM + c16mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[c];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  } else {
    for (int i = 0; i < row; ++i) {
      int dst_r_offset = i * col * stride;
      int r6div = i / C6NUM, r6mod = i % C6NUM;
      for (int j = 0; j < col; ++j) {
        int b16div = j / C16NUM, b16mod = j % C16NUM;
        int c8div = j / C8NUM, c8mod = j % C8NUM;
        size_t ci = dst_r_offset + c8div * C8NUM * stride + c8mod;
        float value = 0;
        for (int d = 0; d < deep; ++d) {
          size_t ai = r6div * deep * C6NUM + d * C6NUM + r6mod;
          size_t bi = b16div * deep * C16NUM + d * C16NUM + b16mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[j];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  }
  return;
}

void MatMul4x8(const float *a, const float *b, float *dst, const float *bias, ActType act_type, int deep, int row,
               int col, int stride, int out_type) {
  if (out_type == OutType_C8) {
    int col_8 = UP_ROUND(col, C8NUM);
    int row_4 = UP_ROUND(row, C4NUM);
    for (int r = 0; r < row_4; r++) {
      for (int c = 0; c < col_8; c++) {
        int r4div = r / C4NUM, r4mod = r % C4NUM;
        int c8div = c / C8NUM, c8mod = c % C8NUM;
        size_t ci = (c8div * C8NUM * row_4 + r * C8NUM + c8mod);
        float value = 0;
        for (int d = 0; d < deep; d++) {
          size_t ai = r4div * deep * C4NUM + d * C4NUM + r4mod;
          size_t bi = c8div * deep * C8NUM + d * C8NUM + c8mod;
          value = value + a[ai] * b[bi];
        }
        if (bias != NULL) value += bias[c];
        if (act_type == ActType_Relu6) value = MSMIN(6.0f, value);
        if (act_type != ActType_No) value = MSMAX(0.0f, value);
        dst[ci] = value;
      }
    }
  }
  return;
}

void MatMulOpt(const float *a, const float *b, float *c, const float *bias, ActType act_type, int deep, int row,
               int col, size_t stride, int out_type) {
//#ifdef ENABLE_ARM64
//  if (out_type == OutType_C8) {
//    MatmulFloatNeon64(a, b, c, bias, (int)act_type, deep, row, col, stride, 0, 0);
//  } else {
//    MatmulFloatNeon64Opt(a, b, c, bias, (int)act_type, deep, row, col, stride, (int)(out_type));
//  }
//#elif ENABLE_ARM32
//  if (out_type == OutType_C8) {
//    MatmulFloatNeon32(a, b, c, bias, (int)act_type, deep, row, col, stride, 0, 0);
//  } else if (out_type == OutType_Nhwc) {
//    MatmulFloatNeon32Opt12x4(a, b, c, bias, (int)act_type, deep, row, col, stride, 1);
//  } else {
//    MatmulFloatNeon32Opt(a, b, c, bias, (int)act_type, deep, row, col, stride, (int)(out_type));
//  }
//#elif ENABLE_AVX
//  if (out_type == OutType_C8) {
    MatmulFloatSse64(a, b, c, bias, (int)act_type, deep, row, col, stride, 0, 0);
//  } else {
//    MatmulFloatAvxOpt(a, b, c, bias, (size_t)act_type, deep, row, col, stride, (size_t)(out_type));
//  }
//#elif ENABLE_SSE
//  if (out_type == OutType_C8) {
//    MatmulFloatSse64(a, b, c, bias, (int)act_type, deep, row, col, stride, 0, 0);
//  } else {
//    MatmulFloatSse64Opt(a, b, c, bias, (int)act_type, deep, row, col, stride, (int)(out_type));
//  }
//#else
//  MatMul12x8(a, b, c, bias, act_type, deep, row, col, stride, out_type);
//#endif
}


void MatVecMul(const float *a, const float *b, float *c, const float *bias, ActType act_type, int depth, int col) {
#ifdef ENABLE_ARM
  MatVecMulFp32(a, b, c, bias, (int)act_type, depth, col);
#endif
}

#ifdef ENABLE_NNACL_INFER_SHAPE
static void SwapDims(int *dims, int index1, int index2) {
  int tmp = dims[index1];
  dims[index1] = dims[index2];
  dims[index2] = tmp;
}

int MatMulInferShape(int **in_shape, int in_num, size_t *dim_size, int *out_shape, int *in_format, int *out_format,
                     int *in_datatype, int *out_datatype, OpParameter *param) {
  *out_datatype = in_datatype[0];
  *out_format = in_format[0];
  if (dim_size[0] < 2 || dim_size[1] < 2) {
    return NNACL_PARAM_INVALID;
  }

  for (int i = 0; i < dim_size[0] - 2; ++i) {
    if (in_shape[0][i] != in_shape[1][i]) {
      return NNACL_PARAM_INVALID;
    }
  }
  MatMulParameter *matmul_param = (MatMulParameter *)param;
  if (matmul_param->a_transpose_) {
    SwapDims(in_shape[0], dim_size[0] - 1, dim_size[0] - 2);
  }
  if (matmul_param->b_transpose_) {
    SwapDims(in_shape[1], dim_size[1] - 1, dim_size[1] - 2);
  }
  for (int i = 0; i < dim_size[0] - 1; ++i) {
    out_shape[i] = in_shape[0][i];
  }
  out_shape[dim_size[0] - 1] = in_shape[1][dim_size[1] - 1];
  return NNACL_OK;
}
#endif

//#ifdef ENABLE_SSE
void MatmulFloatSse64Opt(const float *a, const float *b, float *c, const float *bias, int act_type, int depth, int row,
                         int col, int stride, int write_mode) {
  int C8Steps = row * C8NUM;
  int WinoSteps1 = stride * col;
  int WinoSteps2 = stride * C8NUM;
  for (int r = row; r > 0; r -= C4NUM) {
    const float *srcb_d = b;
    const float *bias_d = bias;
    float *dst = NULL;
    for (int cc = col; cc > 0; cc -= C8NUM) {
      if (write_mode != 0) {  // writec8
        dst = c;
      }
      const float *srca_d = a;
      __m128 dst1 = _mm_setzero_ps();
      __m128 dst2 = _mm_setzero_ps();
      __m128 dst3 = _mm_setzero_ps();
      __m128 dst4 = _mm_setzero_ps();
      __m128 dst5 = _mm_setzero_ps();
      __m128 dst6 = _mm_setzero_ps();
      __m128 dst7 = _mm_setzero_ps();
      __m128 dst8 = _mm_setzero_ps();
      for (int d = depth; d > 0; --d) {
        __m128 b1 = _mm_loadu_ps(srcb_d);
        __m128 b2 = _mm_loadu_ps(srcb_d + 4);
        __m128 a1 = _mm_load_ps1(srca_d);
        __m128 a2 = _mm_load_ps1(srca_d + 1);
        __m128 tmp1 = _mm_mul_ps(b1, a1);
        __m128 tmp2 = _mm_mul_ps(b2, a1);
        __m128 tmp3 = _mm_mul_ps(b1, a2);
        __m128 tmp4 = _mm_mul_ps(b2, a2);
        a1 = _mm_load_ps1(srca_d + 2);
        dst1 = _mm_add_ps(dst1, tmp1);
        dst2 = _mm_add_ps(dst2, tmp2);
        a2 = _mm_load_ps1(srca_d + 3);
        dst3 = _mm_add_ps(dst3, tmp3);
        dst4 = _mm_add_ps(dst4, tmp4);
        tmp1 = _mm_mul_ps(b1, a1);
        tmp2 = _mm_mul_ps(b2, a1);
        tmp3 = _mm_mul_ps(b1, a2);
        tmp4 = _mm_mul_ps(b2, a2);
        dst5 = _mm_add_ps(dst5, tmp1);
        dst6 = _mm_add_ps(dst6, tmp2);
        dst7 = _mm_add_ps(dst7, tmp3);
        dst8 = _mm_add_ps(dst8, tmp4);
        srcb_d += C8NUM;
        srca_d += C4NUM;
      }
      if (bias != NULL) {
        __m128 bias1 = _mm_loadu_ps(bias_d);
        __m128 bias2 = _mm_loadu_ps(bias_d + C4NUM);
        dst1 = _mm_add_ps(dst1, bias1);
        dst2 = _mm_add_ps(dst2, bias2);
        dst3 = _mm_add_ps(dst3, bias1);
        dst4 = _mm_add_ps(dst4, bias2);
        dst5 = _mm_add_ps(dst5, bias1);
        dst6 = _mm_add_ps(dst6, bias2);
        dst7 = _mm_add_ps(dst7, bias1);
        dst8 = _mm_add_ps(dst8, bias2);
        bias_d += C8NUM;
      }
      if (act_type == 3) {
        __m128 relu6 = _mm_set_ps(6.0, 6.0, 6.0, 6.0);
        dst1 = _mm_min_ps(dst1, relu6);
        dst2 = _mm_min_ps(dst2, relu6);
        dst3 = _mm_min_ps(dst3, relu6);
        dst4 = _mm_min_ps(dst4, relu6);
        dst5 = _mm_min_ps(dst5, relu6);
        dst6 = _mm_min_ps(dst6, relu6);
        dst7 = _mm_min_ps(dst7, relu6);
        dst8 = _mm_min_ps(dst8, relu6);
      }
      if (act_type == 1 || act_type == 3) {
        __m128 zero = _mm_setzero_ps();
        dst1 = _mm_max_ps(dst1, zero);
        dst2 = _mm_max_ps(dst2, zero);
        dst3 = _mm_max_ps(dst3, zero);
        dst4 = _mm_max_ps(dst4, zero);
        dst5 = _mm_max_ps(dst5, zero);
        dst6 = _mm_max_ps(dst6, zero);
        dst7 = _mm_max_ps(dst7, zero);
        dst8 = _mm_max_ps(dst8, zero);
      }
      if (write_mode == 2) {  // WriteWino
        c = dst + WinoSteps2;
        _mm_storeu_ps(dst, dst1);
        _mm_storeu_ps(dst + 4, dst2);
        dst += WinoSteps1;
        _mm_storeu_ps(dst, dst3);
        _mm_storeu_ps(dst + 4, dst4);
        dst += WinoSteps1;
        _mm_storeu_ps(dst, dst5);
        _mm_storeu_ps(dst + 4, dst6);
        dst += WinoSteps1;
        _mm_storeu_ps(dst, dst7);
        _mm_storeu_ps(dst + 4, dst8);
      } else if (write_mode == 0) {  // WriteC8
        _mm_storeu_ps(c, dst1);
        _mm_storeu_ps(c + 4, dst2);
        _mm_storeu_ps(c + 8, dst3);
        _mm_storeu_ps(c + 12, dst4);
        _mm_storeu_ps(c + 16, dst5);
        _mm_storeu_ps(c + 20, dst6);
        _mm_storeu_ps(c + 24, dst7);
        _mm_storeu_ps(c + 28, dst8);
        c += C8Steps;
      } else {
        switch (cc) {
          case 1:  // write1
            c = dst + 1;
            _mm_store_ss(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst += stride;
              dst += 1;
            }
            break;
          case 2:  // write2
            c = dst + 2;
            _mm_store_ss(dst, dst1);
            dst1 = _mm_shuffle_ps(dst1, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 1, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst7);
              dst += stride;
              dst += 2;
            }
            break;
          case 3:  // write3
            c = dst + 3;
            _mm_store_ss(dst, dst1);
            dst1 = _mm_shuffle_ps(dst1, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 1, dst1);
            dst1 = _mm_shuffle_ps(dst1, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 2, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst7);
              dst += stride;
              dst += 3;
            }
            break;
          case 4:  // write4
            c = dst + 4;
            _mm_storeu_ps(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              dst += stride;
              dst += 4;
            }
            break;
          case 5:  // write5
            c = dst + 5;
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst += stride;
              dst += 5;
            }
            break;
          case 6:  // write6
            c = dst + 6;
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 5, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst8);
              dst += stride;
              dst += 6;
            }
            break;
          case 7:  // write7
            c = dst + 7;
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 5, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 6, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst8);
              dst += stride;
              dst += 7;
            }
            break;
          default:  // write8
            c = dst + C8NUM;
            _mm_storeu_ps(dst, dst1);
            _mm_storeu_ps(dst + 4, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_storeu_ps(dst + 4, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_storeu_ps(dst + 4, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_storeu_ps(dst + 4, dst8);
              dst += stride;
              dst += C8NUM;
            }
            break;
        }
      }
      if (cc <= C8NUM) {  // write end
        break;
      }
    }  // col end
    a += C4NUM * depth;
    switch (write_mode) {
      case 0:  // C8DstStep
        c += 32;
        break;
      case 2:
        c = dst + WinoSteps2;
        break;
      default:
        c = dst - col;
        break;
    }
    if (r <= C4NUM) {
      break;
    }
  }
}

void MatmulFloatSse64(const float *a, const float *b, float *c, const float *bias, int act_type, int depth, int row,
                      int col, int stride, size_t writeNhwc, size_t WriteWino) {
  size_t DstWinoSteps = stride * C8NUM;
  size_t WriteWinoSteps = stride * col;
  for (int col_tmp = col; col_tmp > 0; col_tmp -= C8NUM) {
    const float *srca_d = a;
    float *dst = c;
    for (int r = row; r > 0; r -= C4NUM) {
      const float *srcb_d = b;
      __m128 dst1 = _mm_setzero_ps();
      __m128 dst2 = _mm_setzero_ps();
      __m128 dst3 = _mm_setzero_ps();
      __m128 dst4 = _mm_setzero_ps();
      __m128 dst5 = _mm_setzero_ps();
      __m128 dst6 = _mm_setzero_ps();
      __m128 dst7 = _mm_setzero_ps();
      __m128 dst8 = _mm_setzero_ps();
      for (int d = 0; d < depth; d++) {
        __m128 b1 = _mm_loadu_ps(srcb_d);
        __m128 b2 = _mm_loadu_ps(srcb_d + 4);
        __m128 a1 = _mm_load_ps1(srca_d);
        __m128 a2 = _mm_load_ps1(srca_d + 1);
        __m128 tmp1 = _mm_mul_ps(b1, a1);
        __m128 tmp2 = _mm_mul_ps(b2, a1);
        __m128 tmp3 = _mm_mul_ps(b1, a2);
        __m128 tmp4 = _mm_mul_ps(b2, a2);
        a1 = _mm_load_ps1(srca_d + 2);
        dst1 = _mm_add_ps(dst1, tmp1);
        dst2 = _mm_add_ps(dst2, tmp2);
        a2 = _mm_load_ps1(srca_d + 3);
        dst3 = _mm_add_ps(dst3, tmp3);
        dst4 = _mm_add_ps(dst4, tmp4);
        tmp1 = _mm_mul_ps(b1, a1);
        tmp2 = _mm_mul_ps(b2, a1);
        tmp3 = _mm_mul_ps(b1, a2);
        tmp4 = _mm_mul_ps(b2, a2);
        dst5 = _mm_add_ps(dst5, tmp1);
        dst6 = _mm_add_ps(dst6, tmp2);
        dst7 = _mm_add_ps(dst7, tmp3);
        dst8 = _mm_add_ps(dst8, tmp4);
        srcb_d += C8NUM;
        srca_d += C4NUM;
      }
      if (bias != NULL) {
        __m128 bias1 = _mm_loadu_ps(bias);
        __m128 bias2 = _mm_loadu_ps(bias + C4NUM);
        dst1 = _mm_add_ps(dst1, bias1);
        dst2 = _mm_add_ps(dst2, bias2);
        dst3 = _mm_add_ps(dst3, bias1);
        dst4 = _mm_add_ps(dst4, bias2);
        dst5 = _mm_add_ps(dst5, bias1);
        dst6 = _mm_add_ps(dst6, bias2);
        dst7 = _mm_add_ps(dst7, bias1);
        dst8 = _mm_add_ps(dst8, bias2);
      }
      if (act_type == 3) {
        __m128 relu6 = _mm_set_ps(6.0, 6.0, 6.0, 6.0);
        dst1 = _mm_min_ps(dst1, relu6);
        dst2 = _mm_min_ps(dst2, relu6);
        dst3 = _mm_min_ps(dst3, relu6);
        dst4 = _mm_min_ps(dst4, relu6);
        dst5 = _mm_min_ps(dst5, relu6);
        dst6 = _mm_min_ps(dst6, relu6);
        dst7 = _mm_min_ps(dst7, relu6);
        dst8 = _mm_min_ps(dst8, relu6);
      }
      if (act_type == 1 || act_type == 3) {
        __m128 zero = _mm_setzero_ps();
        dst1 = _mm_max_ps(dst1, zero);
        dst2 = _mm_max_ps(dst2, zero);
        dst3 = _mm_max_ps(dst3, zero);
        dst4 = _mm_max_ps(dst4, zero);
        dst5 = _mm_max_ps(dst5, zero);
        dst6 = _mm_max_ps(dst6, zero);
        dst7 = _mm_max_ps(dst7, zero);
        dst8 = _mm_max_ps(dst8, zero);
      }
      if (WriteWino != 0) {  // WriteWino
        _mm_storeu_ps(dst, dst1);
        _mm_storeu_ps(dst + 4, dst2);
        dst += WriteWinoSteps;
        _mm_storeu_ps(dst, dst3);
        _mm_storeu_ps(dst + 4, dst4);
        dst += WriteWinoSteps;
        _mm_storeu_ps(dst, dst5);
        _mm_storeu_ps(dst + 4, dst6);
        dst += WriteWinoSteps;
        _mm_storeu_ps(dst, dst7);
        _mm_storeu_ps(dst + 4, dst8);
        dst += WriteWinoSteps;
      } else if (writeNhwc == 0) {  // WriteC8
        _mm_storeu_ps(dst, dst1);
        _mm_storeu_ps(dst + 4, dst2);
        _mm_storeu_ps(dst + 8, dst3);
        _mm_storeu_ps(dst + 12, dst4);
        _mm_storeu_ps(dst + 16, dst5);
        _mm_storeu_ps(dst + 20, dst6);
        _mm_storeu_ps(dst + 24, dst7);
        _mm_storeu_ps(dst + 28, dst8);
        dst += 32;
        c = dst;
      } else {
        switch (col) {
          case 1:  // write1
            _mm_store_ss(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst += stride;
            }
          case 2:  // write2
            _mm_store_ss(dst, dst1);
            dst1 = _mm_shuffle_ps(dst1, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst, dst7);
            }
          case 3:  // write3
            _mm_store_ss(dst, dst1);
            dst1 = _mm_shuffle_ps(dst1, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 1, dst1);
            dst1 = _mm_shuffle_ps(dst1 + 2, dst1, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_store_ss(dst, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst3);
              dst3 = _mm_shuffle_ps(dst3, dst3, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_store_ss(dst, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst5);
              dst5 = _mm_shuffle_ps(dst5, dst5, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_store_ss(dst, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 1, dst7);
              dst7 = _mm_shuffle_ps(dst7, dst7, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 2, dst7);
              dst += stride;
            }
          case 4:  // write4
            _mm_storeu_ps(dst, dst1);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              dst += stride;
            }
          case 5:  // // write5
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst += stride;
            }
          case 6:  // write6
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 5, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst8);
              dst += stride;
            }
          case 7:  // write7
            _mm_storeu_ps(dst, dst1);
            _mm_store_ss(dst + 4, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 5, dst2);
            dst2 = _mm_shuffle_ps(dst2, dst2, _MM_SHUFFLE(0, 3, 2, 1));
            _mm_store_ss(dst + 6, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_store_ss(dst + 4, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst4);
              dst4 = _mm_shuffle_ps(dst4, dst4, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_store_ss(dst + 4, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst6);
              dst6 = _mm_shuffle_ps(dst6, dst6, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_store_ss(dst + 4, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 5, dst8);
              dst8 = _mm_shuffle_ps(dst8, dst8, _MM_SHUFFLE(0, 3, 2, 1));
              _mm_store_ss(dst + 6, dst8);
              dst += stride;
            }
          default:  // write8
            _mm_storeu_ps(dst, dst1);
            _mm_storeu_ps(dst + 4, dst2);
            if (r > 1) {
              dst += stride;
              _mm_storeu_ps(dst, dst3);
              _mm_storeu_ps(dst + 4, dst4);
            }
            if (r > 2) {
              dst += stride;
              _mm_storeu_ps(dst, dst5);
              _mm_storeu_ps(dst + 4, dst6);
            }
            if (r > 3) {
              dst += stride;
              _mm_storeu_ps(dst, dst7);
              _mm_storeu_ps(dst + 4, dst8);
              dst += stride;
            }
        }
      }
      if (r <= C4NUM) {  // WriteEnd
        break;
      }
    }
    b += depth * C8NUM;
    bias += (bias != NULL) ? C8NUM : 0;
    if (WriteWino != 0) {
      c += DstWinoSteps;
    } else if (writeNhwc != 0) {
      c += C8NUM;
    }
    if (col_tmp <= C8NUM) {
      break;
    }
  }
}
//#endif
