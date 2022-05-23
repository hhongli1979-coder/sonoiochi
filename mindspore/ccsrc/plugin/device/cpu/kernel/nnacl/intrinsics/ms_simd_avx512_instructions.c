/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "nnacl/intrinsics/ms_simd_avx512_instructions.h"

__m512 MS_LD512_F32(const void *src) { return _mm512_loadu_ps(src); }
__m512i MS_LD512_EPI32(const void *src) { return _mm512_loadu_si512(src); }
__m512 MS_ADD512_F32(__m512 val1, __m512 val2) { return _mm512_add_ps(val1, val2); }
__m512i MS_ADD512_EPI32(__m512i val1, __m512i val2) { return _mm512_add_epi32(val1, val2); }
__m512 MS_MOV512_F32(float val) { return _mm512_set1_ps(val); }
__m512i MS_MOV512_EPI32(int val) { return _mm512_set1_epi32(val); }
__m512 MS_MLA512_F32(__m512 val1, __m512 val2, __m512 val3) { return _mm512_fmadd_ps(val2, val3, val1); }
void MS_ST512_F32(void *src, __m512 val) { return _mm512_storeu_ps(src, val); }
void MS_ST512_EPI32(void *src, __m512i val) { return _mm512_storeu_si512(src, val); }
__m512 MS_SUB512_F32(__m512 val1, __m512 val2) { return _mm512_sub_ps(val1, val2); }
__m512i MS_SUB512_EPI32(__m512i val1, __m512i val2) { return _mm512_sub_epi32(val1, val2); }
__m512 MS_MAX512_F32(__m512 val1, __m512 val2) { return _mm512_max_ps(val1, val2); }
__m512i MS_MAX512_EPI32(__m512i val1, __m512i val2) { return _mm512_max_epi32(val1, val2); }
__m512 MS_MIN512_F32(__m512 val1, __m512 val2) { return _mm512_min_ps(val1, val2); }
__m512i MS_MIN512_EPI32(__m512i val1, __m512i val2) { return _mm512_min_epi32(val1, val2); }
__m512 MS_SQRT512_F32(__m512 val1) { return _mm512_sqrt_ps(val1); }
__m512 MS_RSQRT512_F32(__m512 val1) { return _mm512_rsqrt14_ps(val1); }
__m512 MS_ABS512_F32(__m512 val1) { return _mm512_abs_ps(val1); }
__m512 MS_ROUND512_F32(__m512 val1) {
  return _mm512_add_round_ps(val1, _mm512_set1_ps(0.0f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
__m512 MS_FLOOR512_F32(__m512 val1) { return _mm512_floor_ps(val1); }
__m512 MS_CEIL512_F32(__m512 val1) { return _mm512_ceil_ps(val1); }
__m512 MS_MUL512_F32(__m512 val1, __m512 val2) { return _mm512_mul_ps(val1, val2); }
__m512i MS_MUL512_EPI32(__m512i val1, __m512i val2) { return _mm512_mullo_epi32(val1, val2); }
__m512 MS_FMADD512_F32(__m512 val1, __m512 val2, __m512 val3) { return _mm512_fmadd_ps(val1, val2, val3); }
__m512 MS_FMSUB512_F32(__m512 val1, __m512 val2, __m512 val3) { return _mm512_fmsub_ps(val1, val2, val3); }
__m512 MS_DIV512_F32(__m512 val1, __m512 val2) { return _mm512_div_ps(val1, val2); }
__m512 MS_DIV512_N_F32(__m512 val1, float val2) { return _mm512_div_ps(val1, _mm512_set1_ps(val2)); }
__m512 MS_MUL512_N_F32(__m512 val1, float val2) { return _mm512_mul_ps(val1, _mm512_set1_ps(val2)); }
__m512i MS_MUL512_N_EPI32(__m512i val1, int val2) { return _mm512_mullo_epi32(val1, _mm512_set1_epi32(val2)); }
__m512i MS_SLLI512_EPI32(__m512i val1, unsigned int val2) { return _mm512_slli_epi32(val1, val2); }
__m512i MS_CVT512PS_EPI32(__m512 val1) { return _mm512_cvttps_epi32(val1); }
__m512 MS_CVT512EPI32_PS(__m512i val1) { return _mm512_cvtepi32_ps(val1); }
__mmask16 MS_CMPGT512_F32(__m512 val1, __m512 val2) { return _mm512_cmp_ps_mask(val1, val2, 30); }  // 30 : great
__mmask16 MS_CMPLE512_F32(__m512 val1, __m512 val2) { return _mm512_cmp_ps_mask(val1, val2, 18); }  // 18 : less
__mmask16 MS_CMPGT512_EPI32(__m512i val1, __m512i val2) { return _mm512_cmpgt_epi32_mask(val1, val2); }
__m512 MS_BLEND512_F32(__m512 val1, __m512 val2, __mmask16 mask) { return _mm512_mask_blend_ps(mask, val1, val2); }
__m512i MS_BLEND512_EPI32(__m512i val1, __m512i val2, __mmask16 mask) {
  return _mm512_mask_blend_epi32(mask, val1, val2);
}
__m512 MS_CAST512_F32_S32(__m512i val1) { return _mm512_castsi512_ps(val1); }
float MS_REDUCE_ADD512_F32(__m512 val1) { return _mm512_reduce_add_ps(val1); }
__m512 MS_SET_ZERO_F32(void) { return _mm512_setzero_ps(); }
__m512 MS_CVTPH_F32(__m256i val1) { return _mm512_cvtph_ps(val1); }
__m256i MS_CVTPS_F32(__m512 val1) { return _mm512_cvtps_ph(val1, 0); }
