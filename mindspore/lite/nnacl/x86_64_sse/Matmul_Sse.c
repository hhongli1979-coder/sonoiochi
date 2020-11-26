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

#ifdef ENABLE_X86_64_SSE
#include "nnacl/fp32/matmul.h"
#include <immintrin.h>
#include <nmmintrin.h>

void RowMajor2Col16Major(float *src_ptr, float *dst_ptr, size_t row, size_t col) {
  size_t row_up_4 = (row + C4NUM - 1) / C4NUM;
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

      __m128 r0, r1, r2, r3, r4, r5, r6, r7;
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
