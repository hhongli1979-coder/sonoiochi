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
#include <stdio.h>
#include <math.h>
#include "nnacl/fp32/add_fp32.h"
#include "nnacl/fp32/arithmetic_fp32.h"
#include "nnacl/add_fp32_simd.h"

// 定义 cpuid 宏（适用于 GCC/Clang/MSVC）
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>  // GCC/Clang 的 cpuid.h
#elif defined(_MSC_VER)
#include <intrin.h>  // MSVC 的 intrinsics
#endif

// 检查 CPU 是否支持某个功能位
static int cpu_has_feature(unsigned int feature) {
  unsigned int eax, ebx, ecx, edx;

// 获取 CPU 功能信息（标准 cpuid 调用）
#if defined(__GNUC__) || defined(__clang__)
  __cpuid(1, eax, ebx, ecx, edx);
#elif defined(_MSC_VER)
  int cpu_info[4];
  __cpuid(cpu_info, 1);
  eax = cpu_info[0];
  ebx = cpu_info[1];
  ecx = cpu_info[2];
  edx = cpu_info[3];
#endif

  // 检查功能位
  switch (feature) {
    case 0x1:
      return (edx & (1 << 25)) ? 1 : 0;  // SSE
    case 0x2:
      return (edx & (1 << 26)) ? 1 : 0;  // SSE2
    case 0x3:
      return (ecx & (1 << 0)) ? 1 : 0;  // SSE3
    case 0x4:
      return (ecx & (1 << 19)) ? 1 : 0;  // SSE4.1
    case 0x5:
      return (ecx & (1 << 20)) ? 1 : 0;  // SSE4.2
    case 0x6:
      return (ecx & (1 << 28)) ? 1 : 0;  // AVX
    case 0x7:
      return (ebx & (1 << 5)) ? 1 : 0;  // AVX2
    case 0x8:
      return (ebx & (1 << 16)) ? 1 : 0;  // AVX512
    default:
      return 0;
  }
}

int ElementOptAdd(const float *in0, const float *in1, float *out, int size, bool first_scalar) {
  int index = 0;
  if (first_scalar) {
    SIMD_RUN_NO_SCALAR(ElementOptAdd, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = in0[0] + in1[index];
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptAdd, index, in1, in0, out, size);
    for (; index < size; index++) {
      out[index] = in0[index] + in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptAddExt(const float *in0, const float *in1, const float alpha, float *out, int size, bool first_scalar) {
  // 1. 检查空指针
  printf("+++shc+++ Pointer Validity Check ===\n");
  printf("in0: %s\n", (in0 ? "Valid" : "NULL"));
  printf("in1: %s\n", (in1 ? "Valid" : "NULL"));
  printf("out: %s\n", (out ? "Valid" : "NULL"));

  if (!in0 || !in1 || !out) {
    fprintf(stderr, "+++shc+++ Error: Null pointer detected!\n");
  }

  // 2. 检查 size 是否合法
  printf("\n+++shc+++=== Size Check ===\n");
  printf("size: %d\n", size);
  if (size <= 0) {
    fprintf(stderr, "+++shc+++ Error: Invalid size (<= 0)!\n");
  }

  // 3. 检查 alpha 是否为 NaN/Inf
  printf("\n+++shc+++=== Alpha Check ===\n");
  printf("+++shc+++alpha: %f\n", alpha);
  if (isnan(alpha)) {
    fprintf(stderr, "+++shc+++Error: alpha is NaN!\n");
  }
  if (isinf(alpha)) {
    fprintf(stderr, "+++shc+++Error: alpha is Inf!\n");
  }

  // 4. 检查标量访问是否越界
  printf("\n+++shc+++=== Scalar Access Check ===\n");
  if (first_scalar) {
    printf("+++shc+++Mode: in0 is scalar (in0[0]), in1 is array\n");
  } else {
    printf("+++shc+++Mode: in1 is scalar (in1[0]), in0 is array\n");
  }

  // 5. 检查是否支持cpu指令
  printf("SSE:   %d\n", cpu_has_feature(0x1));  // SSE
  printf("SSE2:  %d\n", cpu_has_feature(0x2));  // SSE2
  printf("AVX:   %d\n", cpu_has_feature(0x6));  // AVX
  printf("AVX2:  %d\n", cpu_has_feature(0x7));  // AVX2
  printf("AVX512:%d\n", cpu_has_feature(0x8));  // AVX512

  int index = 0;
  if (first_scalar) {
    printf("+++shc+++ 1111\n");
    SIMD_RUN_NO_SCALAR(ElementOptAddExtNum0, index, in0, in1, alpha, out, size);
    printf("+++shc+++ 2222\n");
    for (; index < size; index++) {
      printf("+++shc+++ 3333\n");
      out[index] = in0[0] + in1[index] * alpha;
      printf("+++shc+++ 4444\n");
    }
  } else {
    printf("+++shc+++ 5555\n");
    SIMD_RUN_NO_SCALAR(ElementOptAddExtNum1, index, in0, in1, alpha, out, size);
    printf("+++shc+++ 6666\n");
    for (; index < size; index++) {
      printf("+++shc+++ 7777\n");
      out[index] = in0[index] + in1[0] * alpha;
      printf("+++shc+++ 8888\n");
    }
  }
  printf("+++shc+++ 9999\n");
  return NNACL_OK;
}

int ElementOptAddInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar) {
  int index = 0;
  if (first_scalar) {
    SIMD_RUN_NO_SCALAR(ElementOptAddInt, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = in0[0] + in1[index];
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptAddInt, index, in1, in0, out, size);
    for (; index < size; index++) {
      out[index] = in0[index] + in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptAddRelu(const float *in0, const float *in1, float *out, int size, bool first_scalar) {
  int index = 0;
  if (first_scalar) {
    SIMD_RUN_NO_SCALAR(ElementOptAddRelu, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[0] + in1[index], 0);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptAddRelu, index, in1, in0, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[index] + in1[0], 0);
    }
  }
  return NNACL_OK;
}

int ElementOptAddRelu6(const float *in0, const float *in1, float *out, int size, bool first_scalar) {
  int index = 0;
  if (first_scalar) {
    SIMD_RUN_NO_SCALAR(ElementOptAddRelu6, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[0] + in1[index], 0), 6);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptAddRelu6, index, in1, in0, out, size);
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[index] + in1[0], 0), 6);
    }
  }
  return NNACL_OK;
}

int BroadcastAdd(const float *in0, const float *in1, float *tile_in0, float *tile_in1, float *out, int size,
                 ArithmeticParameter *param) {
  TileDimensionsFp32(in0, in1, tile_in0, tile_in1, param);
  return ElementAdd(tile_in0, tile_in1, out, size);
}

int ElementAdd(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementAdd, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = in0[index] + in1[index];
  }
  return NNACL_OK;
}

int ElementAddExt(const float *in0, const float *in1, const float alpha, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementAddExt, index, in0, in1, alpha, out, size);
  for (; index < size; index++) {
    out[index] = in0[index] + in1[index] * alpha;
  }
  return NNACL_OK;
}

int ElementAddRelu(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementAddRelu, index, in0, in1, out, size);
  for (; index < size; index++) {
    float res = in0[index] + in1[index];
    out[index] = res > 0 ? res : 0;
  }
  return NNACL_OK;
}

int ElementAddRelu6(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementAddRelu6, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = MSMIN(MSMAX(in0[index] + in1[index], 0), 6);
  }
  return NNACL_OK;
}

int ElementAddInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementAddInt, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = in0[index] + in1[index];
  }
  return NNACL_OK;
}
