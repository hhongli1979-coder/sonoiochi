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
#include "nnacl/x86_64_avx/common_utils.h"

__m128i _mm_adds_epi32(__m128i a, __m128i b) {
  __m128i int_min = _mm_set1_epi32(0x80000000);
  __m128i int_max = _mm_set1_epi32(0x7FFFFFFF);

  const __m128i res = _mm_add_epi32(a, b);
  const __m128i sign_and = _mm_and_si128(a, b);
  const __m128i sign_or = _mm_or_si128(a, b);

  const __m128i min_sat_mask = _mm_andnot_si128(res, sign_and);
  const __m128i max_sat_mask = _mm_andnot_si128(sign_or, res);
  const __m128 res_temp =
    _mm_blendv_ps(_mm_castsi128_ps(res), _mm_castsi128_ps(int_min), _mm_castsi128_ps(min_sat_mask));
  return _mm_castps_si128(_mm_blendv_ps(res_temp, _mm_castsi128_ps(int_max), _mm_castsi128_ps(max_sat_mask)));
}

__m128i _mm_rshr_epi32(__m128i a, int shift) {
  const int32_t rounding_const = 1ll << (shift - 1);
  const __m128i rounding = _mm_set1_epi32(rounding_const);
  const __m128i b = _mm_add_epi32(a, rounding);
  return _mm_srli_epi32(b, shift);
}

__m128i _mm_rshl_epi32(__m128i a, int shift) {
  if (shift < 0) {
    return _mm_srli_epi32(a, -shift);
  }
  return _mm_slli_epi32(a, shift);
}

__m128i _mm_qrdmulh_epi32(__m128i a, __m128i b) {
  const int64_t rounding_const = 1ll << 31;
  const __m256i rounding = _mm256_set1_epi64x(rounding_const);
  const __m256i two = _mm256_set1_epi64x(2);
  const __m256i a_64bit = _mm256_cvtepi32_epi64(a);
  const __m256i b_64bit = _mm256_cvtepi32_epi64(b);
  __m256i tmp_out = _mm256_mul_epi32(two, a_64bit);
  tmp_out = _mm256_mul_epi32(b_64bit, tmp_out);
  tmp_out = _mm256_add_epi64(tmp_out, rounding);
  tmp_out = _mm256_srli_epi64(tmp_out, 32);
  const int32_t max_32bit = (1ll << 31) - 1;
  const int32_t min_32bit = -(1ll << 31);
  int64_t *tmp_out_ptr = (int64_t *)&tmp_out;
  int32_t r1 = tmp_out_ptr[0] > max_32bit ? max_32bit : tmp_out_ptr[0];
  r1 = r1 < min_32bit ? min_32bit : r1;
  int32_t r2 = tmp_out_ptr[1] > max_32bit ? max_32bit : tmp_out_ptr[1];
  r2 = r2 < min_32bit ? min_32bit : r2;
  int32_t r3 = tmp_out_ptr[2] > max_32bit ? max_32bit : tmp_out_ptr[2];
  r3 = r3 < min_32bit ? min_32bit : r3;
  int32_t r4 = tmp_out_ptr[3] > max_32bit ? max_32bit : tmp_out_ptr[3];
  r4 = r4 < min_32bit ? min_32bit : r4;
  return _mm_set_epi32(r4, r3, r2, r1);
}
