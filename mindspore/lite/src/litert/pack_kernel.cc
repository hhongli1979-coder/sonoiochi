#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <fstream>
#include <sys/mman.h>

#define USE_ONEDNN

#ifdef USE_ONEDNN
#include "xbyak.h"
#else
#include <immintrin.h>
#endif

extern "C" {
  void RowMajorPackA(long, long, float *, long, float *);
  void RowMajorPackB(long, long, float *, long, float *);
  void ColMajorPackA(long, long, float *, long, float *);
  void ColMajorPackB(long, long, float *, long, float *);
  void SgemmKernel(long, long, long, float *, float *, float *, long);
}

using gemm_fptr_t = void (*)(const int64_t *, const int64_t *, const int64_t *,
            const float *, const float *, const float *, float *, const int64_t,
            const float *, const float *);
using gemm_fptr_custom_t = void (*)(const int64_t *, const int64_t *, const int64_t *,
            float *, float *, float *, int64_t);
using copy_func_t = void (*)(int64_t *m, int64_t *n, float *src,
                            int64_t *lda, float *alpha, float *dst, float *dummy1, float *dummy2, float *row_col_sum);
using pack_custom_func_t = void (*)(long, long, float *, long, float *);

void * g_pack_func_a_row = nullptr;
void * g_pack_func_b_row = nullptr;
void * g_pack_func_a_col = nullptr;
void * g_pack_func_b_col = nullptr;
void *g_kernel_func = nullptr;

#ifndef USE_ONEDNN
void sgemm_kernel(int64_t *size_m, int64_t *size_n, int64_t *size_k, float *pack_a, float *pack_b, float *output, int64_t ldc) {
  __m256 ymm0, ymm1, ymm2, ymm4;
  __m256 ymm00, ymm01, ymm02;
  __m256 ymm10, ymm11, ymm12;
  __m256 ymm20, ymm21, ymm22;
  __m256 ymm30, ymm31, ymm32;
  int64_t m = *size_m;
  int64_t n = *size_n;
  int64_t k = *size_k;
  float *a = pack_a;
  float *c = output;
  int64_t i = 0;
  while (i + 24 <= m) {
    int64_t j = 0;
    float *b = pack_b;
    while (j + 4 <= n) {
          ymm00 = _mm256_loadu_ps(c + j * ldc + i);
          ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);
          ymm02 = _mm256_loadu_ps(c + j * ldc + i + 16);

          ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
          ymm11 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 8);
          ymm12 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 16);

          ymm20 = _mm256_loadu_ps(c + (j + 2) * ldc + i);
          ymm21 = _mm256_loadu_ps(c + (j + 2) * ldc + i + 8);
          ymm22 = _mm256_loadu_ps(c + (j + 2) * ldc + i + 16);

          ymm30 = _mm256_loadu_ps(c + (j + 3) * ldc + i);
          ymm31 = _mm256_loadu_ps(c + (j + 3) * ldc + i + 8);
          ymm32 = _mm256_loadu_ps(c + (j + 3) * ldc + i + 16);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 24);
        ymm1 = _mm256_loadu_ps(a + kk * 24 + 8);
        ymm2 = _mm256_loadu_ps(a + kk * 24 + 16);
        ymm4 = _mm256_broadcast_ss(b + kk * 4);

        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps (ymm2, ymm4, ymm02);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps (ymm1, ymm4, ymm11);
        ymm12 = _mm256_fmadd_ps (ymm2, ymm4, ymm12);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 2);
        ymm20 = _mm256_fmadd_ps (ymm0, ymm4, ymm20);
        ymm21 = _mm256_fmadd_ps (ymm1, ymm4, ymm21);
        ymm22 = _mm256_fmadd_ps (ymm2, ymm4, ymm22);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 3);
        ymm30 = _mm256_fmadd_ps (ymm0, ymm4, ymm30);
        ymm31 = _mm256_fmadd_ps (ymm1, ymm4, ymm31);
        ymm32 = _mm256_fmadd_ps (ymm2, ymm4, ymm32);
      }
        _mm256_storeu_ps(c + j * ldc + i,            ymm00);
        _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);
        _mm256_storeu_ps(c + j * ldc + i + 16,       ymm02);

        _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
        _mm256_storeu_ps(c + (j + 1) * ldc + i + 8,  ymm11);
        _mm256_storeu_ps(c + (j + 1) * ldc + i + 16, ymm12);

        _mm256_storeu_ps(c + (j + 2) * ldc + i,      ymm20);
        _mm256_storeu_ps(c + (j + 2) * ldc + i + 8,  ymm21);
        _mm256_storeu_ps(c + (j + 2) * ldc + i + 16, ymm22);

        _mm256_storeu_ps(c + (j + 3) * ldc + i,      ymm30);
        _mm256_storeu_ps(c + (j + 3) * ldc + i + 8,  ymm31);
        _mm256_storeu_ps(c + (j + 3) * ldc + i + 16, ymm32);
      j += 4;
      b = b + 4 * ldc;
    }
    while (j + 2 <= n) {
          ymm00 = _mm256_loadu_ps(c + j * ldc + i);
          ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);
          ymm02 = _mm256_loadu_ps(c + j * ldc + i + 16);

          ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
          ymm11 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 8);
          ymm12 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 16);

      for (int kk = 0; kk < k; kk++) {
            ymm0 = _mm256_loadu_ps(a + kk * 24);
            ymm1 = _mm256_loadu_ps(a + kk * 24 + 8);
            ymm2 = _mm256_loadu_ps(a + kk * 24 + 16);
        ymm4 = _mm256_broadcast_ss(b + kk * 2);

        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps (ymm2, ymm4, ymm02);

        ymm4 = _mm256_broadcast_ss(b + kk * 2 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps (ymm1, ymm4, ymm11);
        ymm12 = _mm256_fmadd_ps (ymm2, ymm4, ymm12);
      }
          _mm256_storeu_ps(c + j * ldc + i,            ymm00);
          _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);
          _mm256_storeu_ps(c + j * ldc + i + 16,       ymm02);

          _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
          _mm256_storeu_ps(c + (j + 1) * ldc + i + 8,  ymm11);
          _mm256_storeu_ps(c + (j + 1) * ldc + i + 16, ymm12);
      j += 2;
      b = b + 2 * ldc;
    }
    while (j + 1 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);
      ymm02 = _mm256_loadu_ps(c + j * ldc + i + 16);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 24);
        ymm1 = _mm256_loadu_ps(a + kk * 24 + 8);
        ymm2 = _mm256_loadu_ps(a + kk * 24 + 16);
        ymm4 = _mm256_broadcast_ss(b + kk);

        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);
        ymm02 = _mm256_fmadd_ps (ymm2, ymm4, ymm02);
      }
          _mm256_storeu_ps(c + j * ldc + i,            ymm00);
          _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);
          _mm256_storeu_ps(c + j * ldc + i + 16,       ymm02);
      j += 1;
      b = b + ldc;
    }
    i += 24;
    a = a + 24 * k;
  }
  while (i + 16 <= m) {
    int64_t j = 0;
    float *b = pack_b;
    while (j + 4 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);

      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
      ymm11 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 8);

      ymm20 = _mm256_loadu_ps(c + (j + 2) * ldc + i);
      ymm21 = _mm256_loadu_ps(c + (j + 2) * ldc + i + 8);

      ymm30 = _mm256_loadu_ps(c + (j + 3) * ldc + i);
      ymm31 = _mm256_loadu_ps(c + (j + 3) * ldc + i + 8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 16);
        ymm1 = _mm256_loadu_ps(a + kk * 16 + 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 4);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps (ymm1, ymm4, ymm11);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 2);
        ymm20 = _mm256_fmadd_ps (ymm0, ymm4, ymm20);
        ymm21 = _mm256_fmadd_ps (ymm1, ymm4, ymm21);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 3);
        ymm30 = _mm256_fmadd_ps (ymm0, ymm4, ymm30);
        ymm31 = _mm256_fmadd_ps (ymm1, ymm4, ymm31);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);

      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      _mm256_storeu_ps(c + (j + 1) * ldc + i + 8,  ymm11);

      _mm256_storeu_ps(c + (j + 2) * ldc + i,      ymm20);
      _mm256_storeu_ps(c + (j + 2) * ldc + i + 8,  ymm21);

      _mm256_storeu_ps(c + (j + 3) * ldc + i,      ymm30);
      _mm256_storeu_ps(c + (j + 3) * ldc + i + 8,  ymm31);
      j += 4;
      b = b + 4 * ldc;
    }
    while (j + 2 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);

      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
      ymm11 = _mm256_loadu_ps(c + (j + 1) * ldc + i + 8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 16);
        ymm1 = _mm256_loadu_ps(a + kk * 16 + 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 2);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);

        ymm4 = _mm256_broadcast_ss(b + kk * 2 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
        ymm11 = _mm256_fmadd_ps (ymm1, ymm4, ymm11);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);

      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      _mm256_storeu_ps(c + (j + 1) * ldc + i + 8,  ymm11);
      j += 2;
      b = b + 2 * ldc;
    }
    while (j + 1 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm01 = _mm256_loadu_ps(c + j * ldc + i + 8);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 16);
        ymm1 = _mm256_loadu_ps(a + kk * 16 + 8);

        ymm4 = _mm256_broadcast_ss(b + kk);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
        ymm01 = _mm256_fmadd_ps (ymm1, ymm4, ymm01);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + j * ldc + i + 8,        ymm01);

      j += 1;
      b = b + ldc;
    }
    i += 16;
    a = a + 16 * k;
  }
  while (i + 8 <= m) {
    int64_t j = 0;
    float *b = pack_b;
    while (j + 4 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
      ymm20 = _mm256_loadu_ps(c + (j + 2) * ldc + i);
      ymm30 = _mm256_loadu_ps(c + (j + 3) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 4);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 2);
        ymm20 = _mm256_fmadd_ps (ymm0, ymm4, ymm20);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 3);
        ymm30 = _mm256_fmadd_ps (ymm0, ymm4, ymm30);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      _mm256_storeu_ps(c + (j + 2) * ldc + i,      ymm20);
      _mm256_storeu_ps(c + (j + 3) * ldc + i,      ymm30);
      j += 4;
      b = b + 4 * ldc;
    }
    while (j + 2 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 2);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(b + kk * 2 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      j += 2;
      b = b + 2 * ldc;
    }
    while (j + 1 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      j += 1;
      b = b + ldc;
    }
    i += 8;
    a = a + 8 * k;
  }
  while (i + 4 <= m) {
    int64_t j = 0;
    float *b = pack_b;
    while (j + 4 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);
      ymm20 = _mm256_loadu_ps(c + (j + 2) * ldc + i);
      ymm30 = _mm256_loadu_ps(c + (j + 3) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 4);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 2);
        ymm20 = _mm256_fmadd_ps (ymm0, ymm4, ymm20);

        ymm4 = _mm256_broadcast_ss(b + kk * 4 + 3);
        ymm30 = _mm256_fmadd_ps (ymm0, ymm4, ymm30);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      _mm256_storeu_ps(c + (j + 2) * ldc + i,      ymm20);
      _mm256_storeu_ps(c + (j + 3) * ldc + i,      ymm30);
      j += 4;
      b = b + 4 * ldc;
    }
    while (j + 2 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);
      ymm10 = _mm256_loadu_ps(c + (j + 1) * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk * 2);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);

        ymm4 = _mm256_broadcast_ss(b + kk * 2 + 1);
        ymm10 = _mm256_fmadd_ps (ymm0, ymm4, ymm10);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      _mm256_storeu_ps(c + (j + 1) * ldc + i,      ymm10);
      j += 2;
      b = b + 2 * ldc;
    }
    while (j + 1 <= n) {
      ymm00 = _mm256_loadu_ps(c + j * ldc + i);

      for (int kk = 0; kk < k; kk++) {
        ymm0 = _mm256_loadu_ps(a + kk * 8);

        ymm4 = _mm256_broadcast_ss(b + kk);
        ymm00 = _mm256_fmadd_ps (ymm0, ymm4, ymm00);
      }
      _mm256_storeu_ps(c + j * ldc + i,            ymm00);
      j += 1;
      b = b + ldc;
    }
    i += 8;
    a = a + 8 * k;
  }
}

int row_major_pack_a(long k, long mn, float *in, long ld, float *out) { // 24
    __m256 ymm0, ymm1, ymm2;
    __m128 xmm0;
    float d0, d1;
    int i = 0;
    float *input = in;
    float *output = out;
    long tail_size = 24;

    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            ymm0 = _mm256_loadu_ps(row_start_input);
            ymm1 = _mm256_loadu_ps(row_start_input + 8);
            ymm2 = _mm256_loadu_ps(row_start_input + 16);
            _mm256_storeu_ps(row_start_output, ymm0);
            _mm256_storeu_ps(row_start_output + 8, ymm1);
            _mm256_storeu_ps(row_start_output + 16, ymm2);

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 16;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            ymm0 = _mm256_loadu_ps(row_start_input);
            ymm1 = _mm256_loadu_ps(row_start_input + 8);
            _mm256_storeu_ps(row_start_output, ymm0);
            _mm256_storeu_ps(row_start_output + 8, ymm1);

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 8;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            ymm0 = _mm256_loadu_ps(row_start_input);
            _mm256_storeu_ps(row_start_output, ymm0);

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 4;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            xmm0 = _mm_loadu_ps(row_start_input);
            _mm_storeu_ps(row_start_output, xmm0);

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 2;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            d1 = *(row_start_input + 1);
            *(row_start_output) = d0;
            *(row_start_output + 1) = d1;

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 1;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            *(row_start_output) = d0;

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    return 0;
}

int col_major_pack_a(long k, long mn, float *in, long ld, float *out) { // 24
    __m256 ymm0;
    __m128 xmm0;
    float d0, d1, d2, d3, d4, d5, d6, d7;
    int i = 0;
    float *input = in;
    float *output = out;
    long tail_size = 24;

    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 3; ++idx) {
                d0 = *(row_start_input + pos);
                d1 = *(row_start_input + pos + ld * 1);
                d2 = *(row_start_input + pos + ld * 2);
                d3 = *(row_start_input + pos + ld * 3);
                d4 = *(row_start_input + pos + ld * 4);
                d5 = *(row_start_input + pos + ld * 5);
                d6 = *(row_start_input + pos + ld * 6);
                d7 = *(row_start_input + pos + ld * 7);

                ymm0 = _mm256_set_ps(d7, d6, d5, d4, d3, d2, d1, d0);
                _mm256_storeu_ps(row_start_output + idx * 8, ymm0);
                pos += (8 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    tail_size = 16;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 2; ++idx) {
                d0 = *(row_start_input + pos);
                d1 = *(row_start_input + pos + ld * 1);
                d2 = *(row_start_input + pos + ld * 2);
                d3 = *(row_start_input + pos + ld * 3);
                d4 = *(row_start_input + pos + ld * 4);
                d5 = *(row_start_input + pos + ld * 5);
                d6 = *(row_start_input + pos + ld * 6);
                d7 = *(row_start_input + pos + ld * 7);

                ymm0 = _mm256_set_ps(d7, d6, d5, d4, d3, d2, d1, d0);
                _mm256_storeu_ps(row_start_output + idx * 8, ymm0);
                pos += (8 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    tail_size = 8;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 1; ++idx) {
                d0 = *(row_start_input + pos);
                d1 = *(row_start_input + pos + ld * 1);
                d2 = *(row_start_input + pos + ld * 2);
                d3 = *(row_start_input + pos + ld * 3);
                d4 = *(row_start_input + pos + ld * 4);
                d5 = *(row_start_input + pos + ld * 5);
                d6 = *(row_start_input + pos + ld * 6);
                d7 = *(row_start_input + pos + ld * 7);

                ymm0 = _mm256_set_ps(d7, d6, d5, d4, d3, d2, d1, d0);
                _mm256_storeu_ps(row_start_output + idx * 8, ymm0);
                pos += (8 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    tail_size = 4;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 1; ++idx) {
                d0 = *(row_start_input + pos);
                d1 = *(row_start_input + pos + ld * 1);
                d2 = *(row_start_input + pos + ld * 2);
                d3 = *(row_start_input + pos + ld * 3);

                xmm0 = _mm_set_ps(d3, d2, d1, d0);
                _mm_storeu_ps(row_start_output + idx * 8, xmm0);
                pos += (4 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    tail_size = 2;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 1; ++idx) {
                d0 = *(row_start_input + pos);
                d1 = *(row_start_input + pos + ld * 1);

                *(row_start_output + idx * 8) = d0;
                *(row_start_output + idx * 8 + 1) = d1;
                pos += (2 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    tail_size = 1;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            long pos = 0;
            for (int idx = 0; idx < 1; ++idx) {
                d0 = *(row_start_input + pos);

                *(row_start_output + idx * 8) = d0;
                pos += (1 * ld);
            }
            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * k);
        output += (tail_size * k);
        i += tail_size;
    }

    return 0;
}

int row_major_pack_b(long k, long mn, float *in, long ld, float *out) {
    __m128 xmm0;
    float d0, d1, d2, d3;
    int i = 0;
    float *input = in;
    float *output = out;
    long tail_size = 4;
                while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            d1 = *(row_start_input + ld * 1);
            d2 = *(row_start_input + ld * 2);
            d3 = *(row_start_input + ld * 3);

            xmm0 = _mm_set_ps(d3, d2, d1, d0);
            _mm_storeu_ps(row_start_output, xmm0);

            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * ld);
        output += (tail_size * ld);
        i += tail_size;
    }

    tail_size = 2;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            d1 = *(row_start_input + ld * 1);

            *(row_start_output) = d0;
            *(row_start_output + 1) = d1;

            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * ld);
        output += (tail_size * ld);
        i += tail_size;
    }

    tail_size = 1;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            *(row_start_output) = d0;

            row_start_input += 1;
            row_start_output += tail_size;
        }
        input += (tail_size * ld);
        output += (tail_size * ld);
        i += tail_size;
    }

    return 0;
}

int col_major_pack_b(long k, long mn, float *in, long ld, float *out) {
    __m128 xmm0;
    float d0, d1;
    int i = 0;
    float *input = in;
    float *output = out;
    long tail_size = 4;

    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            xmm0 = _mm_loadu_ps(row_start_input);
            _mm_storeu_ps(row_start_output, xmm0);

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 2;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            d1 = *(row_start_input + 1);
            *(row_start_output) = d0;
            *(row_start_output + 1) = d1;

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    tail_size = 1;
    while (i + tail_size <= mn) {
        float *row_start_input = input;
        float *row_start_output = output;
        for (int j = 0; j < k; ++j) {
            d0 = *(row_start_input);
            *(row_start_output) = d0;

            row_start_output += tail_size;
            row_start_input += ld;
        }
        input += tail_size;
        output += (tail_size * k);
        i += tail_size;
    }
    return 0;
}

#else

void *allocBuff(size_t size) {
  int mode = MAP_PRIVATE | MAP_ANONYMOUS;
  int fd = -1;
  void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, mode, fd, 0);
  (void)Xbyak::CodeArray::protect(p, size, Xbyak::CodeArray::PROTECT_RWE);
  return p;
}

void freeBuffer(void *p, size_t size) {
  if (p == 0) return;
  munmap((void*)p, size);
}

void *ReadBuff(void *buff, std::string file_name) {
  std::fstream fin(file_name);
  fin.seekg(0, std::ios::end);
  int length = fin.tellg();
  fin.seekg(0, std::ios::beg);
  fin.read((char*)buff, length);
  return buff;
}

void FreeData() {
  size_t buffer_size = 4096*100;
  if (g_kernel_func) {
    freeBuffer((void *)g_kernel_func, buffer_size);
  }
}
#endif

void InitData() {
  if (g_kernel_func == nullptr) {
#ifdef USE_ONEDNN
    size_t buffer_size = 4096*100;
    void * buffer_a;
    void * buffer_b;
    void * buffer_a_col;
    void * buffer_b_col;
    void * buffer_k;
    buffer_a = allocBuff(buffer_size);
    buffer_b = allocBuff(buffer_size);
    buffer_a_col = allocBuff(buffer_size);
    buffer_b_col = allocBuff(buffer_size);
    buffer_k = allocBuff(buffer_size);
    const char *dirname = getenv("AKG_DIR");
    if (dirname == nullptr) {
      std::cout << "[ERROR] get akg dir failed!" << std::endl;
      return;
    }
    std::string name = dirname;
    ReadBuff(buffer_a, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_f32_copy_an_kern.1.bin");  // KM: mr=24,
    ReadBuff(buffer_b, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_f32_copy_bn_kern.2.bin");  // NK: nr=4

    ReadBuff(buffer_a_col, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_f32_copy_at_kern.3.bin");
    ReadBuff(buffer_b_col, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_f32_copy_bt_kern.4.bin");

    ReadBuff(buffer_k, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_kernel_sgemm_kern.5.bin");
    // ReadBuff(buffer_k, name + "/prebuild/dnnl/dnnl_dump_cpu_jit_avx2_kernel_sgemm_kern.6.bin"); // init C
    g_pack_func_a_row = buffer_a;
    g_pack_func_b_row = buffer_b;
    g_pack_func_a_col = buffer_a_col;
    g_pack_func_b_col = buffer_b_col;

    g_kernel_func = buffer_k;
#else
    g_pack_func_a_row = (void *)(&row_major_pack_a);
    g_pack_func_b_row = (void *)(&row_major_pack_b);
    g_pack_func_a_col = (void *)(&col_major_pack_a);
    g_pack_func_b_col = (void *)(&col_major_pack_b);
    g_kernel_func = (void *)(&sgemm_kernel);
#endif
  }
}

void pack_func(long k, long m, float *a, long lda, float *b, void *func) {
#ifdef USE_ONEDNN
  float alpha = 1.0;
  (*((copy_func_t)func))(&k, &m, (float *)a, &lda, &alpha, (float *)b, nullptr, nullptr, nullptr);
#else
  (*((pack_custom_func_t)func))(k, m, (float *)a, lda, (float *)b);
#endif
}


void ColMajorPackA(long k, long m, float *a, long lda, float *b) {
  pack_func(k, m, a, lda, b, g_pack_func_b_col);
}

void RowMajorPackA(long k, long m, float *a, long lda, float *b) {
  pack_func(k, m, a, lda, b, g_pack_func_b_row);
}

void ColMajorPackB(long k, long m, float *a, long lda, float *b) {
  pack_func(k, m, a, lda, b, g_pack_func_a_col);
}

void RowMajorPackB(long k, long m, float *a, long lda, float *b) {
  pack_func(k, m, a, lda, b, g_pack_func_a_row);
}

void SgemmKernel(int64_t m, int64_t n, int64_t k, float *input1, float *input2, float *out, int64_t ld) {
  int64_t mm = m;
  int64_t nn = n;
  int64_t kk = k;

#ifdef USE_ONEDNN
  float alpha = 1.0;
  (*((gemm_fptr_t)g_kernel_func))(&mm, &nn, &kk, &alpha, input1, input2, out, ld, nullptr, nullptr);
#else
  (*((gemm_fptr_custom_t)g_kernel_func))(&mm, &nn, &kk, input1, input2, out, ld);
#endif
}