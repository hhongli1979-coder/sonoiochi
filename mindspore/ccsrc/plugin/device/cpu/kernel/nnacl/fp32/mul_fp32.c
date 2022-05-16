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
#include "nnacl/fp32/mul_fp32.h"
#include "nnacl/fp32/arithmetic_fp32.h"
#include "nnacl/intrinsics/ms_simd_instructions.h"

int BroadcastMul(const float *in0, const float *in1, float *tile_in0, float *tile_in1, float *out, int size,
                 ArithmeticParameter *param) {
  TileDimensionsFp32(in0, in1, tile_in0, tile_in1, param);
  return ElementMul(tile_in0, tile_in1, out, size);
}

int ElementMul(const float *in0, const float *in1, float *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX512)
  for (; index <= size - C16NUM; index += C16NUM) {
    MS_FLOAT32X16 vin0 = MS_LD512_F32(in0 + index);
    MS_FLOAT32X16 vin1 = MS_LD512_F32(in1 + index);
    MS_FLOAT32X16 vout = MS_MUL512_F32(vin0, vin1);
    MS_ST512_F32(out + index, vout);
  }
#endif

#if defined(ENABLE_AVX)
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
    MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
    MS_FLOAT32X8 vout = MS_MUL256_F32(vin0, vin1);
    MS_ST256_F32(out + index, vout);
  }
#endif

#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
    MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
    MS_FLOAT32X4 vout = MS_MULQ_F32(vin0, vin1);
    MS_STQ_F32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    out[index] = in0[index] * in1[index];
  }
  return NNACL_OK;
}

int ElementMulRelu(const float *in0, const float *in1, float *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX)
  MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
    MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
    MS_FLOAT32X8 vout = MS_MUL256_F32(vin0, vin1);
    vout = MS_BLEND256_F32(zeros_8, vout, MS_CMP256_F32(vout, zeros_8, 30));
    MS_ST256_F32(out + index, vout);
  }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
    MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
    MS_FLOAT32X4 vout = MS_MULQ_F32(vin0, vin1);
    vout = MS_BLENDQ_F32(vout, zeros, MS_CMPLEQ_F32(vout, zeros));
    MS_STQ_F32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    float res = in0[index] * in1[index];
    out[index] = res > 0 ? res : 0;
  }
  return NNACL_OK;
}

int ElementMulRelu6(const float *in0, const float *in1, float *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX)
  MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
  MS_FLOAT32X8 bounds_8 = MS_MOV256_F32(6.0f);
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
    MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
    MS_FLOAT32X8 vout = MS_MIN256_F32(MS_MAX256_F32(MS_MUL256_F32(vin0, vin1), zeros_8), bounds_8);
    MS_ST256_F32(out + index, vout);
  }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
  MS_FLOAT32X4 bounds = MS_MOVQ_F32(6.0f);
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
    MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
    MS_FLOAT32X4 vout = MS_MINQ_F32(MS_MAXQ_F32(MS_MULQ_F32(vin0, vin1), zeros), bounds);
    MS_STQ_F32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    out[index] = MSMIN(MSMAX(in0[index] * in1[index], 0), 6);
  }
  return NNACL_OK;
}

int ElementMulInt(const int *in0, const int *in1, int *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX)
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
    MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
    MS_INT32X8 vout = MS_MUL256_EPI32(vin0, vin1);
    MS_ST256_EPI32(out + index, vout);
  }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
    MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
    MS_INT32X4 vout = MS_MULQ_EPI32(vin0, vin1);
    MS_STQ_EPI32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    out[index] = in0[index] * in1[index];
  }
  return NNACL_OK;
}

int ElementMulReluInt(const int *in0, const int *in1, int *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX)
  MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
    MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
    MS_INT32X8 vout = MS_MUL256_EPI32(vin0, vin1);
    vout = MS_BLEND256_EPI32(zeros_8, vout, MS_CMPGT256_EPI32(vout, zeros_8));
    MS_ST256_EPI32(out + index, vout);
  }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
    MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
    MS_INT32X4 vout = MS_MULQ_EPI32(vin0, vin1);
    vout = MS_BLENDQ_EPI32(zeros, vout, MS_CMPGTQ_EPI32(vout, zeros));
    MS_STQ_EPI32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    int res = in0[index] * in1[index];
    out[index] = res > 0 ? res : 0;
  }
  return NNACL_OK;
}

int ElementMulRelu6Int(const int *in0, const int *in1, int *out, int size) {
  int index = 0;
#if defined(ENABLE_AVX)
  MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
  MS_INT32X8 bounds_8 = MS_MOV256_EPI32(6);
  for (; index <= size - C8NUM; index += C8NUM) {
    MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
    MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
    MS_INT32X8 vout = MS_MIN256_EPI32(MS_MAX256_EPI32(MS_MUL256_EPI32(vin0, vin1), zeros_8), bounds_8);
    MS_ST256_EPI32(out + index, vout);
  }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
  MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
  MS_INT32X4 bounds = MS_MOVQ_EPI32(6);
  for (; index <= size - C4NUM; index += C4NUM) {
    MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
    MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
    MS_INT32X4 vout = MS_MINQ_EPI32(MS_MAXQ_EPI32(MS_MULQ_EPI32(vin0, vin1), zeros), bounds);
    MS_STQ_EPI32(out + index, vout);
  }
#endif
  for (; index < size; index++) {
    out[index] = MSMIN(MSMAX(in0[index] * in1[index], 0), 6);
  }
  return NNACL_OK;
}

int ElementOptMul(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin0_opt_8 = MS_MOV256_F32(in0[0]);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
      MS_FLOAT32X8 vout = MS_MUL256_F32(vin0_opt_8, vin1);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin0_opt = MS_MOVQ_F32(in0[0]);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
      MS_FLOAT32X4 vout = MS_MULQ_F32(vin0_opt, vin1);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = in0[0] * in1[index];
    }
  } else {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin1_opt_8 = MS_MOV256_F32(in1[0]);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
      MS_FLOAT32X8 vout = MS_MUL256_F32(vin0, vin1_opt_8);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin1_opt = MS_MOVQ_F32(in1[0]);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
      MS_FLOAT32X4 vout = MS_MULQ_F32(vin0, vin1_opt);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = in0[index] * in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin0_opt_8 = MS_MOV256_F32(in0[0]);
    MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
      MS_FLOAT32X8 vout = MS_MAX256_F32(MS_MUL256_F32(vin0_opt_8, vin1), zeros_8);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin0_opt = MS_MOVQ_F32(in0[0]);
    MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
      MS_FLOAT32X4 vout = MS_MAXQ_F32(MS_MULQ_F32(vin0_opt, vin1), zeros);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMAX(in0[0] * in1[index], 0);
    }
  } else {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin1_opt_8 = MS_MOV256_F32(in1[0]);
    MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
      MS_FLOAT32X8 vout = MS_MAX256_F32(MS_MUL256_F32(vin0, vin1_opt_8), zeros_8);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin1_opt = MS_MOVQ_F32(in1[0]);
    MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
      MS_FLOAT32X4 vout = MS_MAXQ_F32(MS_MULQ_F32(vin0, vin1_opt), zeros);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMAX(in0[index] * in1[0], 0);
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu6(const float *in0, const float *in1, float *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin0_opt_8 = MS_MOV256_F32(in0[0]);
    MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
    MS_FLOAT32X8 bounds_8 = MS_MOV256_F32(6.0f);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin1 = MS_LD256_F32(in1 + index);
      MS_FLOAT32X8 vout = MS_MIN256_F32(MS_MAX256_F32(MS_MUL256_F32(vin0_opt_8, vin1), zeros_8), bounds_8);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin0_opt = MS_MOVQ_F32(in0[0]);
    MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
    MS_FLOAT32X4 bounds = MS_MOVQ_F32(6.0f);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin1 = MS_LDQ_F32(in1 + index);
      MS_FLOAT32X4 vout = MS_MINQ_F32(MS_MAXQ_F32(MS_MULQ_F32(vin0_opt, vin1), zeros), bounds);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[0] * in1[index], 0), 6);
    }
  } else {
#if defined(ENABLE_AVX)
    MS_FLOAT32X8 vin1_opt_8 = MS_MOV256_F32(in1[0]);
    MS_FLOAT32X8 zeros_8 = MS_MOV256_F32(0.0f);
    MS_FLOAT32X8 bounds_8 = MS_MOV256_F32(6.0f);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_FLOAT32X8 vin0 = MS_LD256_F32(in0 + index);
      MS_FLOAT32X8 vout = MS_MIN256_F32(MS_MAX256_F32(MS_MUL256_F32(vin0, vin1_opt_8), zeros_8), bounds_8);
      MS_ST256_F32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin1_opt = MS_MOVQ_F32(in1[0]);
    MS_FLOAT32X4 zeros = MS_MOVQ_F32(0.0f);
    MS_FLOAT32X4 bounds = MS_MOVQ_F32(6.0f);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
      MS_FLOAT32X4 vout = MS_MINQ_F32(MS_MAXQ_F32(MS_MULQ_F32(vin0, vin1_opt), zeros), bounds);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[index] * in1[0], 0), 6);
    }
  }
  return NNACL_OK;
}

int ElementOptMulInt(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin0_opt_8 = MS_MOV256_EPI32(in0[0]);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
      MS_INT32X8 vout = MS_MUL256_EPI32(vin0_opt_8, vin1);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin0_opt = MS_MOVQ_EPI32(in0[0]);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
      MS_INT32X4 vout = MS_MULQ_EPI32(vin0_opt, vin1);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = in0[0] * in1[index];
    }
  } else {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin1_opt_8 = MS_MOV256_EPI32(in1[0]);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
      MS_INT32X8 vout = MS_MUL256_EPI32(vin0, vin1_opt_8);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin1_opt = MS_MOVQ_EPI32(in1[0]);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
      MS_INT32X4 vout = MS_MULQ_EPI32(vin0, vin1_opt);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = in0[index] * in1[0];
    }
  }
  return NNACL_OK;
}

int ElementOptMulReluInt(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin0_opt_8 = MS_MOV256_EPI32(in0[0]);
    MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
      MS_INT32X8 vout = MS_MAX256_EPI32(MS_MUL256_EPI32(vin0_opt_8, vin1), zeros_8);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin0_opt = MS_MOVQ_EPI32(in0[0]);
    MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
      MS_INT32X4 vout = MS_MAXQ_EPI32(MS_MULQ_EPI32(vin0_opt, vin1), zeros);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMAX(in0[0] * in1[index], 0);
    }
  } else {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin1_opt_8 = MS_MOV256_EPI32(in1[0]);
    MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
      MS_INT32X8 vout = MS_MAX256_EPI32(MS_MUL256_EPI32(vin0, vin1_opt_8), zeros_8);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin1_opt = MS_MOVQ_EPI32(in1[0]);
    MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
      MS_INT32X4 vout = MS_MAXQ_EPI32(MS_MULQ_EPI32(vin0, vin1_opt), zeros);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMAX(in0[index] * in1[0], 0);
    }
  }
  return NNACL_OK;
}

int ElementOptMulRelu6Int(const int *in0, const int *in1, int *out, int size, const ArithmeticParameter *param) {
  int index = 0;
  if (param->in_elements_num0_ == 1) {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin0_opt_8 = MS_MOV256_EPI32(in0[0]);
    MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
    MS_INT32X8 bounds_8 = MS_MOV256_EPI32(6);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin1 = MS_LD256_EPI32(in1 + index);
      MS_INT32X8 vout = MS_MIN256_EPI32(MS_MAX256_EPI32(MS_MUL256_EPI32(vin0_opt_8, vin1), zeros_8), bounds_8);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin0_opt = MS_MOVQ_EPI32(in0[0]);
    MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
    MS_INT32X4 bounds = MS_MOVQ_EPI32(6);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin1 = MS_LDQ_EPI32(in1 + index);
      MS_INT32X4 vout = MS_MINQ_EPI32(MS_MAXQ_EPI32(MS_MULQ_EPI32(vin0_opt, vin1), zeros), bounds);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[0] * in1[index], 0), 6);
    }
  } else {
#if defined(ENABLE_AVX)
    MS_INT32X8 vin1_opt_8 = MS_MOV256_EPI32(in1[0]);
    MS_INT32X8 zeros_8 = MS_MOV256_EPI32(0);
    MS_INT32X8 bounds_8 = MS_MOV256_EPI32(6);
    for (; index <= size - C8NUM; index += C8NUM) {
      MS_INT32X8 vin0 = MS_LD256_EPI32(in0 + index);
      MS_INT32X8 vout = MS_MIN256_EPI32(MS_MAX256_EPI32(MS_MUL256_EPI32(vin0, vin1_opt_8), zeros_8), bounds_8);
      MS_ST256_EPI32(out + index, vout);
    }
#endif
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_INT32X4 vin1_opt = MS_MOVQ_EPI32(in1[0]);
    MS_INT32X4 zeros = MS_MOVQ_EPI32(0);
    MS_INT32X4 bounds = MS_MOVQ_EPI32(6);
    for (; index <= size - C4NUM; index += C4NUM) {
      MS_INT32X4 vin0 = MS_LDQ_EPI32(in0 + index);
      MS_INT32X4 vout = MS_MINQ_EPI32(MS_MAXQ_EPI32(MS_MULQ_EPI32(vin0, vin1_opt), zeros), bounds);
      MS_STQ_EPI32(out + index, vout);
    }
#endif
    for (; index < size; index++) {
      out[index] = MSMIN(MSMAX(in0[index] * in1[0], 0), 6);
    }
  }
  return NNACL_OK;
}

int EementMul2D(const float *in0, const float *in1, float *out, const Unit2D *unit2D) {
  if (unit2D->a[0] != unit2D->b[0]) {
    return NNACL_ERR;
  }
  int64_t stride = unit2D->a[1];
  if (unit2D->a[1] == 1) {
    const float *tmp = in0;
    in0 = in1;
    in1 = tmp;
    stride = unit2D->b[1];
  }
  int64_t batch = unit2D->a[0];
  int64_t cur_batch = 0;
  int64_t stride_byte = stride * C4NUM;
  const float *in1_bak = in1;
  for (; cur_batch <= batch - C4NUM; cur_batch += C4NUM) {
    asm volatile(
      "mov x5, %[in0]\n"
      "add x6, %[in0], %[stride_byte]\n"
      "add x7, %[in0], %[stride_byte], lsl #1\n"
      "add x8, x6, %[stride_byte], lsl #1\n"
      "ldr q16, [%[in1]]\n"
      "mov x9, %[out]\n"
      "add x10, %[out], %[stride_byte]\n"
      "add x11, %[out], %[stride_byte], lsl #1\n"
      "add x12, x10, %[stride_byte], lsl #1\n"
      "mov x13, %[stride]\n"
      "subs x13, x13, #16\n"
      "blt 2f\n"
      "1:\n"
      "ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x5], #64\n"
      "ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x6], #64\n"
      "ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x7], #64\n"
      "ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x8], #64\n"
      "fmul v0.4s, v0.4s, v16.s[0]\n"
      "fmul v1.4s, v1.4s, v16.s[0]\n"
      "fmul v2.4s, v2.4s, v16.s[0]\n"
      "fmul v3.4s, v3.4s, v16.s[0]\n"
      "fmul v4.4s, v4.4s, v16.s[1]\n"
      "fmul v5.4s, v5.4s, v16.s[1]\n"
      "fmul v6.4s, v6.4s, v16.s[1]\n"
      "fmul v7.4s, v7.4s, v16.s[1]\n"
      "fmul v8.4s, v8.4s, v16.s[2]\n"
      "fmul v9.4s, v9.4s, v16.s[2]\n"
      "fmul v10.4s, v10.4s, v16.s[2]\n"
      "fmul v11.4s, v11.4s, v16.s[2]\n"
      "fmul v12.4s, v12.4s, v16.s[3]\n"
      "fmul v13.4s, v13.4s, v16.s[3]\n"
      "fmul v14.4s, v14.4s, v16.s[3]\n"
      "fmul v15.4s, v15.4s, v16.s[3]\n"
      "st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64\n"
      "st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x10], #64\n"
      "st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x11], #64\n"
      "st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x12], #64\n"
      "subs x13, x13, #16\n"
      "bge 1b\n"
      "2:\n"
      "add x13, x13, #16\n"
      "cbz x13, 6f\n"
      "cmp x13, #8\n"
      "blt 3f\n"
      "ld1 {v0.4s, v1.4s}, [x5], #32\n"
      "ld1 {v4.4s, v5.4s}, [x6], #32\n"
      "ld1 {v8.4s, v9.4s}, [x7], #32\n"
      "ld1 {v12.4s, v13.4s}, [x8], #32\n"
      "fmul v0.4s, v0.4s, v16.s[0]\n"
      "fmul v1.4s, v1.4s, v16.s[0]\n"
      "fmul v4.4s, v4.4s, v16.s[1]\n"
      "fmul v5.4s, v5.4s, v16.s[1]\n"
      "fmul v8.4s, v8.4s, v16.s[2]\n"
      "fmul v9.4s, v9.4s, v16.s[2]\n"
      "fmul v12.4s, v12.4s, v16.s[3]\n"
      "fmul v13.4s, v13.4s, v16.s[3]\n"
      "st1 {v0.4s, v1.4s}, [x9], #32\n"
      "st1 {v4.4s, v5.4s}, [x10], #32\n"
      "st1 {v8.4s, v9.4s}, [x11], #32\n"
      "st1 {v12.4s, v13.4s}, [x12], #32\n"
      "sub x13, x13, #8\n"
      "3:\n"
      "cbz x13, 6f\n"
      "cmp x13, #4\n"
      "blt 4f\n"
      "ld1 {v0.4s}, [x5], #16\n"
      "ld1 {v4.4s}, [x6], #16\n"
      "ld1 {v8.4s}, [x7], #16\n"
      "ld1 {v12.4s}, [x8], #16\n"
      "fmul v0.4s, v0.4s, v16.s[0]\n"
      "fmul v4.4s, v4.4s, v16.s[1]\n"
      "fmul v8.4s, v8.4s, v16.s[2]\n"
      "fmul v12.4s, v12.4s, v16.s[3]\n"
      "st1 {v0.4s}, [x9], #16\n"
      "st1 {v4.4s}, [x10], #16\n"
      "st1 {v8.4s}, [x11], #16\n"
      "st1 {v12.4s}, [x12], #16\n"
      "subs x13, x13, #4\n"
      "4:\n"
      "cbz x13, 6f\n"
      "cmp x13, #2\n"
      "blt 5f\n"
      "ld1 {v0.2s}, [x5], #8\n"
      "ld1 {v4.2s}, [x6], #8\n"
      "ld1 {v8.2s}, [x7], #8\n"
      "ld1 {v12.2s}, [x8], #8\n"
      "fmul v0.2s, v0.2s, v16.s[0]\n"
      "fmul v4.2s, v4.2s, v16.s[1]\n"
      "fmul v8.2s, v8.2s, v16.s[2]\n"
      "fmul v12.2s, v12.2s, v16.s[3]\n"
      "st1 {v0.2s}, [x9], #8\n"
      "st1 {v4.2s}, [x10], #8\n"
      "st1 {v8.2s}, [x11], #8\n"
      "st1 {v12.2s}, [x12], #8\n"
      "subs x13, x13, #2\n"
      "5:\n"
      "cbz x13, 6f\n"
      "ldr s0, [x5]\n"
      "ldr s4, [x6]\n"
      "ldr s8, [x7]\n"
      "ldr s12, [x8]\n"
      "fmul s0, s0, v16.s[0]\n"
      "fmul s4, s4, v16.s[1]\n"
      "fmul s8, s8, v16.s[2]\n"
      "fmul s12, s12, v16.s[3]\n"
      "str s0, [x9]\n"
      "str s4, [x10]\n"
      "str s8, [x11]\n"
      "str s12, [x12]\n"
      "6:\n"

      :
      : [ in0 ] "r"(in0), [ in1 ] "r"(in1_bak), [ out ] "r"(out), [ stride ] "r"(stride),
        [ stride_byte ] "r"(stride_byte), [ batch ] "r"(cur_batch)
      : "cc", "memory", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "v0", "v1", "v2", "v3", "v4", "v5",
        "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16");
    in0 += stride * C4NUM;
    in1_bak += C4NUM;
    out += stride * C4NUM;
  }
  for (; cur_batch < batch; ++cur_batch) {
#if defined(ENABLE_NEON) || defined(ENABLE_SSE)
    MS_FLOAT32X4 vin1_opt = MS_MOVQ_F32(in1[cur_batch]);
    int64_t index = 0;
    for (; index <= stride - C4NUM; index += C4NUM) {
      MS_FLOAT32X4 vin0 = MS_LDQ_F32(in0 + index);
      MS_FLOAT32X4 vout = MS_MULQ_F32(vin0, vin1_opt);
      MS_STQ_F32(out + index, vout);
    }
#endif
    for (; index < stride; index++) {
      out[index] = in0[index] * in1[cur_batch];
    }
    in0 += stride;
    out += stride;
  }
  return NNACL_OK;
}
