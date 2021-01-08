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
#include <x86intrin.h>
void TiledC4MatmulFp32(float *dst, const float *src, const float *weight, size_t cal_num, size_t ic4, size_t oc4) {
  const float *src_tmp = src;
  for (int i = 0; i < oc4; ++i) {
    float *dst_tmp = dst;
    src = src_tmp;
    size_t ic4_tmp = ic4 - 1;
    __m256 weight_data[2];
    weight_data[0] = _mm256_loadu_ps(weight);
    weight_data[1] = _mm256_loadu_ps(weight + 8);
    weight += 16;

    // first
    __m128 src1 = _mm_set_ps1(*src);
    __m128 src2 = _mm_set_ps1(*(src + 1));
    __m128 src3 = _mm_set_ps1(*(src + 2));
    __m128 src4 = _mm_set_ps1(*(src + 3));
    __m256 src12 = _mm256_set_m128(src2, src1);
    __m256 src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst1 = _mm256_mul_ps(weight_data[0], src12);
    dst1 = _mm256_fmadd_ps(weight_data[1], src34, dst1);

    // second
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst2 = _mm256_mul_ps(weight_data[0], src12);
    dst2 = _mm256_fmadd_ps(weight_data[1], src34, dst2);

    // three
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst3 = _mm256_mul_ps(weight_data[0], src12);
    dst3 = _mm256_fmadd_ps(weight_data[1], src34, dst3);

    // four
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst4 = _mm256_mul_ps(weight_data[0], src12);
    dst4 = _mm256_fmadd_ps(weight_data[1], src34, dst4);

    // five
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst5 = _mm256_mul_ps(weight_data[0], src12);
    dst5 = _mm256_fmadd_ps(weight_data[1], src34, dst5);

    // six
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst6 = _mm256_mul_ps(weight_data[0], src12);
    dst6 = _mm256_fmadd_ps(weight_data[1], src34, dst6);

    // seven
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst7 = _mm256_mul_ps(weight_data[0], src12);
    dst7 = _mm256_fmadd_ps(weight_data[1], src34, dst7);

    // eight
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src12 = _mm256_set_m128(src2, src1);
    src34 = _mm256_set_m128(src4, src3);
    src += 4;
    __m256 dst8 = _mm256_mul_ps(weight_data[0], src12);
    dst8 = _mm256_fmadd_ps(weight_data[1], src34, dst8);

    for (; ic4_tmp != 0; ic4_tmp -= 1) {
      weight_data[0] = _mm256_loadu_ps(weight);
      weight_data[1] = _mm256_loadu_ps(weight + 8);
      weight += 16;

      // first
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst1 = _mm256_mul_ps(weight_data[0], src12);
      dst1 = _mm256_fmadd_ps(weight_data[1], src34, dst1);

      // second
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst2 = _mm256_mul_ps(weight_data[0], src12);
      dst2 = _mm256_fmadd_ps(weight_data[1], src34, dst2);

      // three
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst3 = _mm256_mul_ps(weight_data[0], src12);
      dst3 = _mm256_fmadd_ps(weight_data[1], src34, dst3);

      // four
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst4 = _mm256_mul_ps(weight_data[0], src12);
      dst4 = _mm256_fmadd_ps(weight_data[1], src34, dst4);

      // five
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst5 = _mm256_mul_ps(weight_data[0], src12);
      dst5 = _mm256_fmadd_ps(weight_data[1], src34, dst5);

      // six
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst6 = _mm256_mul_ps(weight_data[0], src12);
      dst6 = _mm256_fmadd_ps(weight_data[1], src34, dst6);

      // seven
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst7 = _mm256_mul_ps(weight_data[0], src12);
      dst7 = _mm256_fmadd_ps(weight_data[1], src34, dst7);

      // eight
      src1 = _mm_set_ps1(*src);
      src2 = _mm_set_ps1(*(src + 1));
      src3 = _mm_set_ps1(*(src + 2));
      src4 = _mm_set_ps1(*(src + 3));
      src12 = _mm256_set_m128(src2, src1);
      src34 = _mm256_set_m128(src4, src3);
      src += 4;
      dst8 = _mm256_mul_ps(weight_data[0], src12);
      dst8 = _mm256_fmadd_ps(weight_data[1], src34, dst8);
    }
    __m128 d1 = _mm256_extractf128_ps(dst1, 0) + _mm256_extractf128_ps(dst1, 1);
    __m128 d3 = _mm256_extractf128_ps(dst2, 0) + _mm256_extractf128_ps(dst2, 1);
    __m128 d5 = _mm256_extractf128_ps(dst3, 0) + _mm256_extractf128_ps(dst3, 1);
    __m128 d7 = _mm256_extractf128_ps(dst4, 0) + _mm256_extractf128_ps(dst4, 1);
    __m128 d9 = _mm256_extractf128_ps(dst5, 0) + _mm256_extractf128_ps(dst5, 1);
    __m128 d11 = _mm256_extractf128_ps(dst6, 0) + _mm256_extractf128_ps(dst6, 1);
    __m128 d13 = _mm256_extractf128_ps(dst7, 0) + _mm256_extractf128_ps(dst7, 1);
    __m128 d15 = _mm256_extractf128_ps(dst8, 0) + _mm256_extractf128_ps(dst8, 1);
    _mm_storeu_ps(dst, d1);
    _mm_storeu_ps(dst + 4, d3);
    _mm_storeu_ps(dst + 8, d5);
    _mm_storeu_ps(dst + 12, d7);
    _mm_storeu_ps(dst + 16, d9);
    _mm_storeu_ps(dst + 20, d11);
    _mm_storeu_ps(dst + 24, d13);
    _mm_storeu_ps(dst + 28, d15);
    dst = dst_tmp + cal_num;
  }
}

#ifdef ENABLE_SSE
#include <x86intrin.h>
#include "nnacl/fp32/common_func_fp32.h"
void TiledC4MatmulFp32(float *dst, const float *src, const float *weight, size_t cal_num, size_t ic4, size_t oc4) {
  const float *src_tmp = src;
  for (int i = 0; i < oc4; ++i) {
    float *dst_tmp = dst;
    src = src_tmp;
    size_t ic4_tmp = ic4 - 1;
    __m128 weight_data[4];
    weight_data[0] = _mm_loadu_ps(weight);
    weight_data[1] = _mm_loadu_ps(weight + 4);
    weight_data[2] = _mm_loadu_ps(weight + 8);
    weight_data[3] = _mm_loadu_ps(weight + 12);
    weight += 16;

    // first
    __m128 src1 = _mm_set_ps1(*src);
    __m128 src2 = _mm_set_ps1(*(src + 1));
    __m128 src3 = _mm_set_ps1(*(src + 2));
    __m128 src4 = _mm_set_ps1(*(src + 3));
    src += 4;
    __m128 dst1 = _mm_mul_ps(weight_data[0], src1);
    dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[1], src2));
    dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[2], src3));
    dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[3], src4));

    // second
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src += 4;
    __m128 dst2 = _mm_mul_ps(weight_data[0], src1);
    dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[1], src2));
    dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[2], src3));
    dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[3], src4));

    // three
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src += 4;
    __m128 dst3 = _mm_mul_ps(weight_data[0], src1);
    dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[1], src2));
    dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[2], src3));
    dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[3], src4));

    // four
    src1 = _mm_set_ps1(*src);
    src2 = _mm_set_ps1(*(src + 1));
    src3 = _mm_set_ps1(*(src + 2));
    src4 = _mm_set_ps1(*(src + 3));
    src += 4;
    __m128 dst4 = _mm_mul_ps(weight_data[0], src1);
    dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[1], src2));
    dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[2], src3));
    dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[3], src4));

    // five
    src1 = _mm_set_ps1(*src);
    __m128 dst5 = _mm_mul_ps(weight_data[0], src1);
    src2 = _mm_set_ps1(*(src + 1));
    dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[1], src2));
    src3 = _mm_set_ps1(*(src + 2));
    dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[2], src3));
    src4 = _mm_set_ps1(*(src + 3));
    dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[3], src4));
    src += 4;

    // six
    src1 = _mm_set_ps1(*src);
    __m128 dst6 = _mm_mul_ps(weight_data[0], src1);
    src2 = _mm_set_ps1(*(src + 1));
    dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[1], src2));
    src3 = _mm_set_ps1(*(src + 2));
    dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[2], src3));
    src4 = _mm_set_ps1(*(src + 3));
    dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[3], src4));
    src += 4;

    // seven
    src1 = _mm_set_ps1(*src);
    __m128 dst7 = _mm_mul_ps(weight_data[0], src1);
    src2 = _mm_set_ps1(*(src + 1));
    dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[1], src2));
    src3 = _mm_set_ps1(*(src + 2));
    dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[2], src3));
    src4 = _mm_set_ps1(*(src + 3));
    dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[3], src4));
    src += 4;

    // eight
    src1 = _mm_set_ps1(*src);
    __m128 dst8 = _mm_mul_ps(weight_data[0], src1);
    src2 = _mm_set_ps1(*(src + 1));
    dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[1], src2));
    src3 = _mm_set_ps1(*(src + 2));
    dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[2], src3));
    src4 = _mm_set_ps1(*(src + 3));
    dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[3], src4));
    src += 4;

    for (; ic4_tmp != 0; ic4_tmp -= 1) {
      weight_data[0] = _mm_loadu_ps(weight);
      weight_data[1] = _mm_loadu_ps(weight + 4);
      weight_data[2] = _mm_loadu_ps(weight + 8);
      weight_data[3] = _mm_loadu_ps(weight + 12);
      weight += 16;

      // first
      src1 = _mm_set_ps1(*src);
      dst1 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst1 = _mm_add_ps(dst1, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // second
      src1 = _mm_set_ps1(*src);
      dst2 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst2 = _mm_add_ps(dst2, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // three
      src1 = _mm_set_ps1(*src);
      dst3 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst3 = _mm_add_ps(dst3, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // four
      src1 = _mm_set_ps1(*src);
      dst4 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst4 = _mm_add_ps(dst4, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // five
      src1 = _mm_set_ps1(*src);
      dst5 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst5 = _mm_add_ps(dst5, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // six
      src1 = _mm_set_ps1(*src);
      dst6 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst6 = _mm_add_ps(dst6, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // seven
      src1 = _mm_set_ps1(*src);
      dst7 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst7 = _mm_add_ps(dst7, _mm_mul_ps(weight_data[3], src4));
      src += 4;

      // eight
      src1 = _mm_set_ps1(*src);
      dst8 = _mm_mul_ps(weight_data[0], src1);
      src2 = _mm_set_ps1(*(src + 1));
      dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[1], src2));
      src3 = _mm_set_ps1(*(src + 2));
      dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[2], src3));
      src4 = _mm_set_ps1(*(src + 3));
      dst8 = _mm_add_ps(dst8, _mm_mul_ps(weight_data[3], src4));
      src += 4;
    }
    _mm_storeu_ps(dst, dst1);
    _mm_storeu_ps(dst + 4, dst2);
    _mm_storeu_ps(dst + 8, dst3);
    _mm_storeu_ps(dst + 12, dst4);
    _mm_storeu_ps(dst + 16, dst5);
    _mm_storeu_ps(dst + 20, dst6);
    _mm_storeu_ps(dst + 24, dst7);
    _mm_storeu_ps(dst + 28, dst8);
    dst = dst_tmp + cal_num;
  }
}


#endif
