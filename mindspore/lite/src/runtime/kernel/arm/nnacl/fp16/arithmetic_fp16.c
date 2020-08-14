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

#include "nnacl/fp16/arithmetic_fp16.h"
#include <arm_neon.h>

int ElementMulFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vmulq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = input0[index] * input1[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementMulReluFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vmulq_f16(vin0, vin1);
    vout = vmaxq_f16(vout, zeros);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMAX(input0[index] * input1[index], 0);
  }

  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementMulRelu6Fp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  float16x8_t bounds = {6, 6, 6, 6, 6, 6, 6, 6};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vminq_f16(vmaxq_f16(vmulq_f16(vin0, vin1), zeros), bounds);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMIN(MSMAX(input0[index] * input1[index], 0), 6);
  }

  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastMulFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementMulFp16(tile_input0, tile_input1, output, element_size);
}

int ElementAddFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vaddq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = input0[index] + input1[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementAddReluFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vaddq_f16(vin0, vin1);
    vout = vmaxq_f16(vout, zeros);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }

    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMAX(input0[index] + input1[index], 0);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementAddRelu6Fp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  float16x8_t bounds = {6, 6, 6, 6, 6, 6, 6, 6};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vminq_f16(vmaxq_f16(vaddq_f16(vin0, vin1), zeros), bounds);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMIN(MSMAX(input0[index] + input1[index], 0), 6);
  }

  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastAddFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementAddFp16(tile_input0, tile_input1, output, element_size);
}

int ElementSubFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vsubq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = input0[index] - input1[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementSubReluFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vsubq_f16(vin0, vin1);
    vout = vmaxq_f16(vout, zeros);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMAX(input0[index] - input1[index], 0);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementSubRelu6Fp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  float16x8_t bounds = {6, 6, 6, 6, 6, 6, 6, 6};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vminq_f16(vmaxq_f16(vsubq_f16(vin0, vin1), zeros), bounds);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = MSMIN(MSMAX(input0[index] - input1[index], 0), 6);
  }

  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastSubFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementSubFp16(tile_input0, tile_input1, output, element_size);
}

int ElementDivFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
      if (input1_fp16[i] == 0) {
        return NNACL_ERRCODE_DIVISOR_ZERO;
      }
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vdivq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    if (input1[index] == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
    output[index] = input0[index] / input1[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementDivReluFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
      if (input1_fp16[i] == 0) {
        return NNACL_ERRCODE_DIVISOR_ZERO;
      }
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vmaxq_f16(vdivq_f16(vin0, vin1), zeros);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    if (input1[index] == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
    output[index] = MSMAX(input0[index] / input1[index], 0);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementDivRelu6Fp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};
  float16x8_t bounds = {6, 6, 6, 6, 6, 6, 6, 6};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
      if (input1_fp16[i] == 0) {
        return NNACL_ERRCODE_DIVISOR_ZERO;
      }
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vminq_f16(vmaxq_f16(vdivq_f16(vin0, vin1), zeros), bounds);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    if (input1[index] == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
    output[index] = MSMIN(MSMAX(input0[index] / input1[index], 0), 6);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastDivFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                     int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementDivFp16(tile_input0, tile_input1, output, element_size);
}

int ElementFloorModFp16(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    if (input1[i] == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
    output[i] = input0[i] - floorf(input0[i] / input1[i]) * input1[i];
  }
  return NNACL_OK;
}

int BroadcastFloorModFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementFloorModFp16(tile_input0, tile_input1, output, element_size);
}

int ElementFloorDivFp16(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    if (input1[i] == 0) {
      return NNACL_ERRCODE_DIVISOR_ZERO;
    }
    output[i] = floorf(input0[i] / input1[i]);
  }
  return NNACL_OK;
}

int BroadcastFloorDivFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementFloorDivFp16(tile_input0, tile_input1, output, element_size);
}

int ElementLogicalAndFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  uint16x8_t mask = vmovq_n_u16(((uint16_t)(1u << 15) - 1));
  uint16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    uint16x8_t vin0 = vandq_u16(vreinterpretq_s16_f16(vld1q_f16(input0_fp16)), mask);
    uint16x8_t vin1 = vandq_u16(vreinterpretq_s16_f16(vld1q_f16(input1_fp16)), mask);
    float16x8_t vout = vbslq_f16(vceqq_u16(vandq_u16(vin0, vin1), zeros), vfalse, vtrue);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)((bool)(input0[index]) & (bool)(input1[index]));
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int ElementSquaredDifferenceFp16(float *input0, float *input1, float *output, int element_size) {
  ElementSubFp16(input0, input1, output, element_size);
  return ElementMulFp16(output, output, output, element_size);
}

int BroadcastSquaredDifferenceFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                                   int element_size, ArithmeticParameter *param) {
  BroadcastSubFp16(input0, input1, tile_input0, tile_input1, output, element_size, param);
  return ElementMulFp16(output, output, output, element_size);
}

int BroadcastLogicalAndFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                            int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementLogicalAndFp16(tile_input0, tile_input1, output, element_size);
}

int ElementLogicalOrFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;

  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  uint16x8_t mask = vmovq_n_u16(((uint16_t)(1u << 15) - 1));
  uint16x8_t zeros = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    uint16x8_t vin0 = vandq_u16(vreinterpretq_s16_f16(vld1q_f16(input0_fp16)), mask);
    uint16x8_t vin1 = vandq_u16(vreinterpretq_s16_f16(vld1q_f16(input1_fp16)), mask);
    float16x8_t vout = vbslq_f16(vceqq_u16(vorrq_u16(vin0, vin1), zeros), vfalse, vtrue);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)((bool)(input0[index]) | (bool)(input1[index]));
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastLogicalOrFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                           int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementLogicalOrFp16(tile_input0, tile_input1, output, element_size);
}

int ElementMaximumFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);

  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vmaxq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = input0[index] > input1[index] ? input0[index] : input1[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastMaximumFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementMaximumFp16(tile_input0, tile_input1, output, element_size);
}

int ElementMinimumFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vminq_f16(vin0, vin1);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = input0[index] > input1[index] ? input1[index] : input0[index];
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastMinimumFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementMinimumFp16(tile_input0, tile_input1, output, element_size);
}

int ElementNotEqualFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vceqq_f16(vin0, vin1), vfalse, vtrue);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] != input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastNotEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                          int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementNotEqualFp16(tile_input0, tile_input1, output, element_size);
}

int ElementEqualFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vceqq_f16(vin0, vin1), vtrue, vfalse);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] == input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                       int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementEqualFp16(tile_input0, tile_input1, output, element_size);
}

int ElementLessFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vcltq_f16(vin0, vin1), vtrue, vfalse);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] < input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastLessFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                      int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementLessFp16(tile_input0, tile_input1, output, element_size);
}

int ElementLessEqualFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vcleq_f16(vin0, vin1), vtrue, vfalse);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] <= input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastLessEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                           int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementLessEqualFp16(tile_input0, tile_input1, output, element_size);
}

int ElementGreaterFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vcgtq_f16(vin0, vin1), vtrue, vfalse);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] > input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastGreaterFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementGreaterFp16(tile_input0, tile_input1, output, element_size);
}

int ElementGreaterEqualFp16(float *input0, float *input1, float *output, int element_size) {
  int block_mod = element_size % C8NUM;
  int block_c8 = element_size - block_mod;
  float16_t *input0_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *input1_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16_t *output_fp16 = (float16_t *)malloc(sizeof(float16_t) * C8NUM);
  float16x8_t vtrue = {1, 1, 1, 1, 1, 1, 1, 1};
  float16x8_t vfalse = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int index = 0; index < block_c8; index += C8NUM) {
    for (int i = 0; i < C8NUM; ++i) {
      input0_fp16[i] = (float16_t)input0[i];
      input1_fp16[i] = (float16_t)input1[i];
    }
    float16x8_t vin0 = vld1q_f16(input0_fp16);
    float16x8_t vin1 = vld1q_f16(input1_fp16);
    float16x8_t vout = vbslq_f16(vcgeq_f16(vin0, vin1), vtrue, vfalse);
    vst1q_f16(output_fp16, vout);
    for (int i = 0; i < C8NUM; ++i) {
      output[i] = (float)output_fp16[i];
    }
    input0 += C8NUM;
    input1 += C8NUM;
    output += C8NUM;
  }
  for (int index = 0; index < block_mod; ++index) {
    output[index] = (float)(input0[index] >= input1[index]);
  }
  free(input0_fp16);
  free(input1_fp16);
  free(output_fp16);
  return NNACL_OK;
}

int BroadcastGreaterEqualFp16(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                              int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  return ElementGreaterEqualFp16(tile_input0, tile_input1, output, element_size);
}
