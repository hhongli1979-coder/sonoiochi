/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_NNACL_AVX512_INTRINSICS_MS_SIMD_INSTRUCTIONS_H_
#define MINDSPORE_NNACL_AVX512_INTRINSICS_MS_SIMD_INSTRUCTIONS_H_

#include <float.h>
#include <math.h>

#ifdef _MSC_VER
#include <immintrin.h>
#define MS_F32X16_GETI(src, i) src.m512_f32[i]
#else
#include <x86intrin.h>
#define MS_F32X16_GETI(src, i) src[i]
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MS_FLOAT32X16 __m512
#define MS_INT32X16 __m512i
#define MS_MASK512_TYPE __mmask16

__m512 MS_LD512_F32(const void *src);
__m512i MS_LD512_EPI32(const void *src);
__m512 MS_ADD512_F32(__m512 val1, __m512 val2);
__m512i MS_ADD512_EPI32(__m512i val1, __m512i val2);
__m512 MS_MOV512_F32(float val);
__m512i MS_MOV512_EPI32(int val);
__m512 MS_MLA512_F32(__m512 val1, __m512 val2, __m512 val3);
void MS_ST512_F32(void *src, __m512 val);
void MS_ST512_EPI32(void *src, __m512i val);
__m512 MS_SUB512_F32(__m512 val1, __m512 val2);
__m512i MS_SUB512_EPI32(__m512i val1, __m512i val2);
__m512 MS_MAX512_F32(__m512 val1, __m512 val2);
__m512i MS_MAX512_EPI32(__m512i val1, __m512i val2);
__m512 MS_MIN512_F32(__m512 val1, __m512 val2);
__m512i MS_MIN512_EPI32(__m512i val1, __m512i val2);
__m512 MS_SQRT512_F32(__m512 val1);
__m512 MS_RSQRT512_F32(__m512 val1);
__m512 MS_ABS512_F32(__m512 val1);
__m512 MS_ROUND512_F32(__m512 val1);
__m512 MS_FLOOR512_F32(__m512 val1);
__m512 MS_CEIL512_F32(__m512 val1);
__m512 MS_MUL512_F32(__m512 val1, __m512 val2);
__m512i MS_MUL512_EPI32(__m512i val1, __m512i val2);
__m512 MS_FMADD512_F32(__m512 val1, __m512 val2, __m512 val3);
__m512 MS_FMSUB512_F32(__m512 val1, __m512 val2, __m512 val3);
__m512 MS_DIV512_F32(__m512 val1, __m512 val2);
__m512 MS_DIV512_N_F32(__m512 val1, float val2);
__m512 MS_MUL512_N_F32(__m512 val1, float val2);
__m512i MS_MUL512_N_EPI32(__m512i val1, int val2);
__m512i MS_SLLI512_EPI32(__m512i val1, unsigned int val2);
__m512i MS_CVT512PS_EPI32(__m512 val1);
__m512 MS_CVT512EPI32_PS(__m512i val1);
__mmask16 MS_CMP512_F32(__m512 val1, __m512 val2, const int val3);
__mmask16 MS_CMPGT512_F32(__m512 val1, __m512 val2);
__mmask16 MS_CMPLE512_F32(__m512 val1, __m512 val2);
__mmask16 MS_CMPGT512_EPI32(__m512i val1, __m512i val2);
__m512 MS_BLEND512_F32(__m512 val1, __m512 val2, __mmask16 mask);
__m512i MS_BLEND512_EPI32(__m512i val1, __m512i val2, __mmask16 mask);
__m512 MS_CAST512_F32_S32(__m512i val1);
float MS_REDUCE_ADD512_F32(__m512 val1);
__m512 MS_SET_ZERO_F32(void);
__m512 MS_CVTPH_F32(__m256i val);
__m256i MS_CVTPS_F32(__m512 val1);

static inline float MS_GET_MAX512_F32(__m512 src) {
  float result = MS_F32X16_GETI(src, 0);
  for (int i = 1; i < 16; i++) {  // avx512 block num : 16
    result = fmaxf(result, MS_F32X16_GETI(src, i));
  }
  return result;
}

static inline float MS_GET_SUM512_F32(__m512 src) {
  float result = MS_F32X16_GETI(src, 0);
  for (int i = 1; i < 16; i++) {  // avx512 block num : 16
    result = result + MS_F32X16_GETI(src, i);
  }
  return result;
}

#define MS_DIV512_EPI32(src1, src2) MS_CVT512PS_EPI32(MS_DIV512_F32(MS_CVT512EPI32_PS(src1), MS_CVT512EPI32_PS(src2)))
#define MS512_INT32_TO_FLOAT32(src) MS_CVT512EPI32_PS(src)
#define MS512_FLOAT32_TO_INT32(src) MS_CVT512PS_EPI32(src)

static inline MS_FLOAT32X16 simd_exp512_f32(MS_FLOAT32X16 input) {
  static MS_FLOAT32X16 maxv = {88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f,
                               88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f, 88.0f};
  static MS_FLOAT32X16 minv = {-88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f,
                               -88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f, -88.0f};
  static MS_FLOAT32X16 param0 = {0.693147f, 0.693147f, 0.693147f, 0.693147f, 0.693147f, 0.693147f,
                                 0.693147f, 0.693147f, 0.693147f, 0.693147f, 0.693147f, 0.693147f,
                                 0.693147f, 0.693147f, 0.693147f, 0.693147f};
  static MS_FLOAT32X16 param1 = {1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120,
                                 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120,
                                 1.0f / 120, 1.0f / 120, 1.0f / 120, 1.0f / 120};
  static MS_FLOAT32X16 param2 = {1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24,
                                 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24,
                                 1.0f / 24, 1.0f / 24, 1.0f / 24, 1.0f / 24};
  static MS_FLOAT32X16 param3 = {1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6,
                                 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6, 1.0f / 6};
  static MS_FLOAT32X16 param4 = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f,
                                 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
  static MS_FLOAT32X16 param5 = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  input = MS_MAX512_F32(minv, MS_MIN512_F32(input, maxv));
  MS_INT32X16 integer = MS_CVT512PS_EPI32(MS_DIV512_F32(input, param0));
  MS_FLOAT32X16 decimal = MS_SUB512_F32(input, MS_MUL512_F32(MS_CVT512EPI32_PS(integer), param0));
  MS_INT32X16 int_exp = MS_SLLI512_EPI32(MS_ADD512_EPI32(integer, MS_MOV512_EPI32(127)), 23);  // calc : (x + 127) << 23
  MS_FLOAT32X16 tmp = MS_MUL512_F32(decimal, (MS_ADD512_F32(param2, MS_MUL512_F32(decimal, param1))));
  tmp = MS_MUL512_F32(decimal, MS_ADD512_F32(param4, MS_MUL512_F32(decimal, MS_ADD512_F32(param3, tmp))));
  MS_FLOAT32X16 decimal_exp = MS_ADD512_F32(param5, MS_MUL512_F32(decimal, MS_ADD512_F32(param5, tmp)));
  return MS_MUL512_F32(decimal_exp, MS_CAST512_F32_S32(int_exp));
}

static inline void simd_exp512(MS_FLOAT32X16 input, float *dst) {
  MS_FLOAT32X16 res = simd_exp512_f32(input);
  MS_ST512_F32(dst, res);
}

static inline MS_FLOAT32X16 MS_TANHX16_F32(MS_FLOAT32X16 src) {
  static const MS_FLOAT32X16 data0 = {378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f,
                                      378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f, 378.0f};
  static const MS_FLOAT32X16 data1 = {17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f,
                                      17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f, 17325.0f};
  static const MS_FLOAT32X16 data2 = {135135.0f, 135135.0f, 135135.0f, 135135.0f, 135135.0f, 135135.0f,
                                      135135.0f, 135135.0f, 135135.0f, 135135.0f, 135135.0f, 135135.0f,
                                      135135.0f, 135135.0f, 135135.0f, 135135.0f};
  static const MS_FLOAT32X16 data3 = {28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f,
                                      28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f, 28.0f};
  static const MS_FLOAT32X16 data4 = {3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f,
                                      3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f, 3150.0f};
  static const MS_FLOAT32X16 data5 = {62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f,
                                      62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f, 62370.0f};
  static const MS_FLOAT32X16 neg = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f,
                                    -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
  static const MS_FLOAT32X16 pos = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                                    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  MS_FLOAT32X16 square = MS_MUL512_F32(src, src);
  MS_FLOAT32X16 a = MS_MUL512_F32(
    MS_ADD512_F32(MS_MUL512_F32(MS_ADD512_F32(MS_MUL512_F32(MS_ADD512_F32(square, data0), square), data1), square),
                  data2),
    src);
  MS_FLOAT32X16 b = MS_ADD512_F32(
    MS_MUL512_F32(MS_ADD512_F32(MS_MUL512_F32(MS_ADD512_F32(MS_MUL512_F32(data3, square), data4), square), data5),
                  square),
    data2);
  return MS_MIN512_F32(MS_MAX512_F32(MS_DIV512_F32(a, b), neg), pos);
}

#define MS_LOAD512X8_F32(src, input_ptr, num)               \
  MS_FLOAT32X16 src##1 = MS_LD512_F32(input_ptr);           \
  MS_FLOAT32X16 src##2 = MS_LD512_F32(input_ptr + 1 * num); \
  MS_FLOAT32X16 src##3 = MS_LD512_F32(input_ptr + 2 * num); \
  MS_FLOAT32X16 src##4 = MS_LD512_F32(input_ptr + 3 * num); \
  MS_FLOAT32X16 src##5 = MS_LD512_F32(input_ptr + 4 * num); \
  MS_FLOAT32X16 src##6 = MS_LD512_F32(input_ptr + 5 * num); \
  MS_FLOAT32X16 src##7 = MS_LD512_F32(input_ptr + 6 * num); \
  MS_FLOAT32X16 src##8 = MS_LD512_F32(input_ptr + 7 * num);

#define MS_LOAD512X4_F32(src, input_ptr, num)               \
  MS_FLOAT32X16 src##1 = MS_LD512_F32(input_ptr);           \
  MS_FLOAT32X16 src##2 = MS_LD512_F32(input_ptr + 1 * num); \
  MS_FLOAT32X16 src##3 = MS_LD512_F32(input_ptr + 2 * num); \
  MS_FLOAT32X16 src##4 = MS_LD512_F32(input_ptr + 3 * num);

#define MS_FMADD512X8_F32(src, weight, dst)       \
  dst##1 = MS_MLA512_F32(dst##1, src##1, weight); \
  dst##2 = MS_MLA512_F32(dst##2, src##2, weight); \
  dst##3 = MS_MLA512_F32(dst##3, src##3, weight); \
  dst##4 = MS_MLA512_F32(dst##4, src##4, weight); \
  dst##5 = MS_MLA512_F32(dst##5, src##5, weight); \
  dst##6 = MS_MLA512_F32(dst##6, src##6, weight); \
  dst##7 = MS_MLA512_F32(dst##7, src##7, weight); \
  dst##8 = MS_MLA512_F32(dst##8, src##8, weight);

#define MS_FMADD512X4_F32(src, weight, dst)       \
  dst##1 = MS_MLA512_F32(src##1, weight, dst##1); \
  dst##2 = MS_MLA512_F32(src##2, weight, dst##2); \
  dst##3 = MS_MLA512_F32(src##3, weight, dst##3); \
  dst##4 = MS_MLA512_F32(src##4, weight, dst##4);

#define MS_SET_ZERO512X8_F32(dst)           \
  MS_FLOAT32X16 dst##1 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##2 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##3 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##4 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##5 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##6 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##7 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##8 = MS_SET_ZERO_F32();

#define MS_SET_ZERO512X4_F32(dst)           \
  MS_FLOAT32X16 dst##1 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##2 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##3 = MS_SET_ZERO_F32(); \
  MS_FLOAT32X16 dst##4 = MS_SET_ZERO_F32();

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_AVX512_INTRINSICS_MS_SIMD_INSTRUCTIONS_H_
