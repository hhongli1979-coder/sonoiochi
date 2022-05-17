/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include "nnacl/fp32/mul_fp32.h"
#include "nnacl/fp32/arithmetic_fp32.h"
#include "nnacl/intrinsics/ms_simd_instructions.h"
#ifdef ENABLE_AVX512
#include "nnacl/avx512/mul_fp32_avx512.h"
#endif

#ifdef ENABLE_AVX
#include "nnacl/avx/mul_fp32_avx.h"
#endif

#ifdef ENABLE_SSE
#include "nnacl/sse/mul_fp32_sse.h"
#endif

#ifdef ENABLE_ARM
#include "nnacl/neon/mul_fp32_neon.h"
#endif

int BroadcastMul(const float *in0, const float *in1, float *tile_in0, float *tile_in1, float *out, int size,
                 ArithmeticParameter *param) {
  TileDimensionsFp32(in0, in1, tile_in0, tile_in1, param);
  return ElementMul(tile_in0, tile_in1, out, size);
}

int ElementMul(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMul, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = in0[index] * in1[index];
  }
  return NNACL_OK;
}

int ElementMulRelu(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMulRelu, index, in0, in1, out, size);
  for (; index < size; index++) {
    float res = in0[index] * in1[index];
    out[index] = res > 0 ? res : 0;
  }
  return NNACL_OK;
}

int ElementMulRelu6(const float *in0, const float *in1, float *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMulRelu6, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = MSMIN(MSMAX(in0[index] * in1[index], 0), 6);
  }
  return NNACL_OK;
}

int ElementMulInt(const int *in0, const int *in1, int *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMulInt, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = in0[index] * in1[index];
  }
  return NNACL_OK;
}

int ElementMulReluInt(const int *in0, const int *in1, int *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMulReluInt, index, in0, in1, out, size);
  for (; index < size; index++) {
    int res = in0[index] * in1[index];
    out[index] = res > 0 ? res : 0;
  }
  return NNACL_OK;
}

int ElementMulRelu6Int(const int *in0, const int *in1, int *out, int size) {
  int index = 0;

  SIMD_RUN_NO_SCALAR(ElementMulRelu6Int, index, in0, in1, out, size);
  for (; index < size; index++) {
    out[index] = MSMIN(MSMAX(in0[index] * in1[index], 0), 6);
  }
  return NNACL_OK;
}

int ElementOptMul(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulNum0, index, in0, in1, out, size);

    for (; index < size; index++) {
      out[index] = in0[0] * in1[index];
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulNum1, index, in0, in1, out, size);

    for (; index < size; index++) {
      out[index] = in0[index] * in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulReluNum0, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[0] * in1[index], 0);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulReluNum1, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[index] * in1[0], 0);
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu6(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulRelu6Num0, index, in0, in1, out, size);

    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[0] * in1[index], 0), 6);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulRelu6Num1, index, in0, in1, out, size);

    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[index] * in1[0], 0), 6);
    }
  }
  return NNACL_OK;
}

int ElementOptMulInt(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulIntNum0, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = in0[0] * in1[index];
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulIntNum1, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = in0[index] * in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptMulReluInt(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulReluIntNum0, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[0] * in1[index], 0);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulReluIntNum1, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMAX(in0[index] * in1[0], 0);
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu6Int(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
    SIMD_RUN_NO_SCALAR(ElementOptMulRelu6IntNum0, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[0] * in1[index], 0), 6);
    }
  } else {
    SIMD_RUN_NO_SCALAR(ElementOptMulRelu6IntNum1, index, in0, in1, out, size);
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[index] * in1[0], 0), 6);
    }
  }
  return NNACL_OK;
}

#if defined(SERVER_INFERENCE)
typedef void (*MulKernel)(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
#if defined(ENABLE_ARM64) && !defined(__APPLE__)
void MulKNK1NoAct(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NNoAct(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NNoAct(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKNK1WithRelu(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NWithRelu(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NWithRelu(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKNK1WithRelu6(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NWithRelu6(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NWithRelu6(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKNK1NoActInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NNoActInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NNoActInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKNK1WithReluInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NWithReluInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NWithReluInt(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKNK1WithRelu6Int(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulKN1NWithRelu6Int(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
void MulK11NWithRelu6Int(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1);
#else
#define NoAct(out, compare) out
#define MulKNK1Kernel(FUNC_NAME, TYPE, COMPUTE_BODY0, COMPUTE_BODY1, MAX, MIN)                                \
  void FUNC_NAME(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1) { \
    const TYPE *src0 = in0;                                                                                   \
    const TYPE *src1 = in1;                                                                                   \
    TYPE *dst = out;                                                                                          \
    int64_t k = shape0[0];                                                                                    \
    int64_t n = shape0[1];                                                                                    \
    if (shape0[1] < shape1[1]) {                                                                              \
      src0 = in1;                                                                                             \
      src1 = in0;                                                                                             \
      n = shape1[1];                                                                                          \
    }                                                                                                         \
    int64_t row = 0;                                                                                          \
    for (int64_t max_block_row = k - C4NUM; row <= max_block_row; row += C4NUM) {                             \
      int col = 0;                                                                                            \
      TYPE src1_0 = src1[row];                                                                                \
      TYPE src1_1 = src1[row + 1];                                                                            \
      TYPE src1_2 = src1[row + 2];                                                                            \
      TYPE src1_3 = src1[row + 3];                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY0, col, src0, src1_0, src1_1, src1_2, src1_3, dst, n);                   \
      if (col < n) {                                                                                          \
        const TYPE *src0_1 = src0 + n;                                                                        \
        const TYPE *src0_2 = src0 + (n << 1);                                                                 \
        const TYPE *src0_3 = src0_2 + n;                                                                      \
        TYPE *dst_1 = dst + n;                                                                                \
        TYPE *dst_2 = dst + (n << 1);                                                                         \
        TYPE *dst_3 = dst_2 + n;                                                                              \
        for (; col < n; ++col) {                                                                              \
          dst[col] = MIN(MAX(src0[col] * src1_0, 0), 6);                                                      \
          dst_1[col] = MIN(MAX(src0_1[col] * src1_1, 0), 6);                                                  \
          dst_2[col] = MIN(MAX(src0_2[col] * src1_2, 0), 6);                                                  \
          dst_3[col] = MIN(MAX(src0_3[col] * src1_3, 0), 6);                                                  \
        }                                                                                                     \
      }                                                                                                       \
      src0 += C4NUM * n;                                                                                      \
      dst += C4NUM * n;                                                                                       \
    }                                                                                                         \
    for (; row < k; ++row) {                                                                                  \
      int col = 0;                                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY1, col, src0, src1 + row, dst, n);                                       \
      for (; col < n; ++col) {                                                                                \
        dst[col] = MIN(MAX(src0[col] * src1[row], 0), 6);                                                     \
      }                                                                                                       \
      src0 += n;                                                                                              \
      dst += n;                                                                                               \
    }                                                                                                         \
  }

#define MulKN1NKernel(FUNC_NAME, TYPE, COMPUTE_BODY0, COMPUTE_BODY1, MAX, MIN)                                \
  void FUNC_NAME(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1) { \
    const TYPE *src0 = in0;                                                                                   \
    const TYPE *src1 = in1;                                                                                   \
    TYPE *dst = out;                                                                                          \
    int64_t k = shape0[0];                                                                                    \
    int64_t n = shape0[1];                                                                                    \
    if (shape0[0] < shape1[0]) {                                                                              \
      src0 = in1;                                                                                             \
      src1 = in0;                                                                                             \
      k = shape1[0];                                                                                          \
    }                                                                                                         \
    int64_t row = 0;                                                                                          \
    for (int64_t max_block_row = k - C4NUM; row <= max_block_row; row += C4NUM) {                             \
      int col = 0;                                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY0, col, src0, src1, dst, n);                                             \
      if (col < n) {                                                                                          \
        const TYPE *src0_1 = src0 + n;                                                                        \
        const TYPE *src0_2 = src0 + (n << 1);                                                                 \
        const TYPE *src0_3 = src0_2 + n;                                                                      \
        TYPE *dst_1 = dst + n;                                                                                \
        TYPE *dst_2 = dst + (n << 1);                                                                         \
        TYPE *dst_3 = dst_2 + n;                                                                              \
        for (; col < n; ++col) {                                                                              \
          dst[col] = MIN(MAX(src0[col] * src1[col], 0), 6);                                                   \
          dst_1[col] = MIN(MAX(src0_1[col] * src1[col], 0), 6);                                               \
          dst_2[col] = MIN(MAX(src0_2[col] * src1[col], 0), 6);                                               \
          dst_3[col] = MIN(MAX(src0_3[col] * src1[col], 0), 6);                                               \
        }                                                                                                     \
      }                                                                                                       \
      src0 += C4NUM * n;                                                                                      \
      dst += C4NUM * n;                                                                                       \
    }                                                                                                         \
    for (; row < k; ++row) {                                                                                  \
      int col = 0;                                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY1, col, src0, src1 + row, dst, n);                                       \
      for (; col < n; ++col) {                                                                                \
        dst[col] = MIN(MAX(src0[col] * src1[col], 0), 6);                                                     \
      }                                                                                                       \
      src0 += n;                                                                                              \
      dst += n;                                                                                               \
    }                                                                                                         \
  }

#define MulK11NKernel(FUNC_NAME, TYPE, COMPUTE_BODY0, COMPUTE_BODY1, MAX, MIN)                                \
  void FUNC_NAME(const void *in0, const void *in1, void *out, const int64_t *shape0, const int64_t *shape1) { \
    const TYPE *src0 = in0;                                                                                   \
    const TYPE *src1 = in1;                                                                                   \
    TYPE *dst = out;                                                                                          \
    int64_t k = shape0[0];                                                                                    \
    int64_t n = shape1[1];                                                                                    \
    if ((k + n) == C2NUM) {                                                                                   \
      src0 = in1;                                                                                             \
      src1 = in0;                                                                                             \
      k = shape1[0];                                                                                          \
      n = shape0[1];                                                                                          \
    }                                                                                                         \
    int64_t row = 0;                                                                                          \
    for (int64_t max_block_row = k - C4NUM; row <= max_block_row; row += C4NUM) {                             \
      int col = 0;                                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY0, col, src0 + row, src1, dst, n);                                       \
      if (col < n) {                                                                                          \
        TYPE *dst_1 = dst + n;                                                                                \
        TYPE *dst_2 = dst + (n << 1);                                                                         \
        TYPE *dst_3 = dst_2 + n;                                                                              \
        for (; col < n; ++col) {                                                                              \
          dst[col] = MIN(MAX(src0[row] * src1[col], 0), 6);                                                   \
          dst_1[col] = MIN(MAX(src0[row + 1] * src1[col], 0), 6);                                             \
          dst_2[col] = MIN(MAX(src0[row + 2] * src1[col], 0), 6);                                             \
          dst_3[col] = MIN(MAX(src0[row + 3] * src1[col], 0), 6);                                             \
        }                                                                                                     \
      }                                                                                                       \
      dst += C4NUM * n;                                                                                       \
    }                                                                                                         \
    for (; row < k; ++row) {                                                                                  \
      int col = 0;                                                                                            \
      SIMD_RUN_NO_SCALAR(COMPUTE_BODY1, col, src0 + row, src1, dst, n);                                       \
      for (; col < n; ++col) {                                                                                \
        dst[col] = MIN(MAX(src0[row] * src1[col], 0), 6);                                                     \
      }                                                                                                       \
      src0 += n;                                                                                              \
      dst += n;                                                                                               \
    }                                                                                                         \
  }

MulKNK1Kernel(MulKNK1NoAct, float, MulKNK1NoActR4, ElementOptMulNum1, NoAct, NoAct);
MulKN1NKernel(MulKN1NNoAct, float, MulKN1NNoActR4, ElementMul, NoAct, NoAct);
MulK11NKernel(MulK11NNoAct, float, MulK11NNoActR4, ElementOptMulNum0, NoAct, NoAct);
MulKNK1Kernel(MulKNK1WithRelu, float, MulKNK1ReluR4, ElementOptMulReluNum1, MSMAX, NoAct);
MulKN1NKernel(MulKN1NWithRelu, float, MulKN1NReluR4, ElementMulRelu, MSMAX, NoAct);
MulK11NKernel(MulK11NWithRelu, float, MulK11NReluR4, ElementOptMulReluNum0, MSMAX, NoAct);
MulKNK1Kernel(MulKNK1WithRelu6, float, MulKNK1Relu6R4, ElementOptMulRelu6Num1, MSMAX, MSMIN);
MulKN1NKernel(MulKN1NWithRelu6, float, MulKN1NRelu6R4, ElementMulRelu6, MSMAX, MSMIN);
MulK11NKernel(MulK11NWithRelu6, float, MulK11NRelu6R4, ElementOptMulRelu6Num0, MSMAX, MSMIN);

MulKNK1Kernel(MulKNK1NoActInt, int, MulKNK1NoActIntR4, ElementOptMulIntNum1, NoAct, NoAct);
MulKN1NKernel(MulKN1NNoActInt, int, MulKN1NNoActIntR4, ElementMulInt, NoAct, NoAct);
MulK11NKernel(MulK11NNoActInt, int, MulK11NNoActIntR4, ElementOptMulIntNum0, NoAct, NoAct);
MulKNK1Kernel(MulKNK1WithReluInt, int, MulKNK1ReluIntR4, ElementOptMulReluIntNum1, MSMAX, NoAct);
MulKN1NKernel(MulKN1NWithReluInt, int, MulKN1NReluIntR4, ElementMulReluInt, MSMAX, NoAct);
MulK11NKernel(MulK11NWithReluInt, int, MulK11NReluIntR4, ElementOptMulReluIntNum0, MSMAX, NoAct);
MulKNK1Kernel(MulKNK1WithRelu6Int, int, MulKNK1Relu6IntR4, ElementOptMulRelu6IntNum1, MSMAX, MSMIN);
MulKN1NKernel(MulKN1NWithRelu6Int, int, MulKN1NRelu6IntR4, ElementMulRelu6Int, MSMAX, MSMIN);
MulK11NKernel(MulK11NWithRelu6Int, int, MulK11NRelu6IntR4, ElementOptMulRelu6IntNum0, MSMAX, MSMIN);
#endif

void ElementMul2D(const void *in0, const void *in1, void *out, int64_t *unit_shape0, int64_t *unit_shape1, int act_type,
                  int data_type) {
  MulKernel kernels[C2NUM][C3NUM][C3NUM] = {
    MulKNK1NoAct,        MulKN1NNoAct,        MulK11NNoAct,       MulKNK1WithRelu,    MulKN1NWithRelu,
    MulK11NWithRelu,     MulKNK1WithRelu6,    MulKN1NWithRelu6,   MulK11NWithRelu6,   MulKNK1NoActInt,
    MulKN1NNoActInt,     MulK11NNoActInt,     MulKNK1WithReluInt, MulKN1NWithReluInt, MulK11NWithReluInt,
    MulKNK1WithRelu6Int, MulKN1NWithRelu6Int, MulK11NWithRelu6Int};
  int first_index = (data_type == kNumberTypeFloat32 || data_type == kNumberTypeFloat) ? 0 : 1;
  int second_index = (act_type == ActType_No ? 0 : (act_type == ActType_Relu ? 1 : 2));
  int third_index = (unit_shape0[1] == unit_shape1[1] ? 1 : (unit_shape0[0] == unit_shape1[0] ? 0 : 2));
  kernels[first_index][second_index][third_index](in0, in1, out, unit_shape0, unit_shape1);
}
#endif
