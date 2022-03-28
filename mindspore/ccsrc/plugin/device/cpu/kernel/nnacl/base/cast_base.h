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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_NNACL_BASE_CAST_BASE_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_NNACL_BASE_CAST_BASE_H_

#include "nnacl/op_base.h"
#include "nnacl/nnacl_common.h"

#ifdef __cplusplus
extern "C" {
#endif

inline void BoolToFloat32(const bool *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float)input[i];
  }
}

inline void Uint8ToFloat32(const uint8_t *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float)input[i];
  }
}

// 32 bits, block_size : (512/256/128/32), block_num : (16/8/4/1)
#define SimdInt32ToFloat32CoreCalc(block_size, block_num, input, output, number, index)           \
  for (int block_max_size = number - block_num + 1; index < block_max_size; index += block_num) { \
    MS_INT_32xN(block_num) value = MS_LD_EPI32(block_size, input + index);                        \
    MS_ST_F32(block_size, output + index, MS_INT32_TO_FLOAT32(block_size, value));                \
  }

inline void Int32ToFloat32(const int32_t *input, float *output, int number) {
  int index = 0;

  MS_SIMD_RUN_NO_SCALAR(SimdInt32ToFloat32CoreCalc, input, output, number, index);

  for (; index < number; ++index) {
    output[index] = (float)input[index];
  }
}

inline void Int64ToFloat32(const int64_t *input, float *output, int number) {
  int index_r = 0;
  int index_w = 0;

#if defined(ENABLE_AVX512)  // only support avx512
  for (int block_max_size = number - SIMD256_BLOCK32 + 1; index_w < block_max_size;
       index_w += SIMD256_BLOCK32, index_r += SIMD512_BLOCK32) {
    MS_INT32X16 val = MS_LD512_EPI32(input + index_r);           // read int64 x 8 = 512 data
    MS_ST256_F32(input + index_w, MS512_INT64_TO_FLOAT32(val));  // store float32 x 8 = 256 data
  }
#endif

  for (; index_w < number; ++index_w) {
    output[index_w] = (float)input[index_w];
  }
}

#ifdef ENABLE_FP16
inline void Int64ToFp16(const int64_t *input, float16_t *output, int number) {
  for (int index = 0; index < number; ++index) {
    output[index] = (float16_t)input[index];
  }
}

inline void Int32ToFp16(const int32_t *input, float16_t *output, int number) {
  int index_r = 0, index_w = 0;

#if defined(ENABLE_AVX512)  // only support avx512
  for (int block_max_size = number - SIMD512_BLOCK32 + 1; index_r < block_max_size;
       index_r += SIMD512_BLOCK32, index_w += SIMD256_BLOCK32) {
    MS_INT32X16 val1 = MS_LD512_EPI32(input + index_r);        // read int32 x 16 = 512 data
    MS_ST256_F32(input + index_w, MS_INT32_TO_FLOAT16(val1));  // store float16 x 16 = 256 data
  }
#endif

  for (; index_r < number; ++index_r) {
    output[index_r] = (float16_t)input[index_r];
  }
}

inline void BoolToFp16(const bool *input, float16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float16_t)input[i];
  }
}

inline void Uint8ToFp16(const uint8_t *input, float16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float16_t)input[i];
  }
}

inline void Float32ToFp16(const float *input, float16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float16_t)(input[i]);
  }
}

inline void Fp16ToFloat32(const float16_t *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float)(input[i]);
  }
}
#else
inline void Fp16ToFloat32(const uint16_t *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = ShortToFloat32(input[i]);
  }
}

inline void Float32ToFp16(const float *input, uint16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = Float32ToShort(input[i]);
  }
}
#endif

// 32 bits, block_size : (512/256/128/32), block_num : (16/8/4/1)
#define SimdFloat32ToInt32CoreCalc(block_size, block_num, input, output, number, index)           \
  for (int block_max_size = number - block_num + 1; index < block_max_size; index += block_num) { \
    MS_FLOAT_32xN(block_num) value = MS_LD_F32(block_size, input + index);                        \
    MS_ST_EPI32(block_size, output + index, MS_FLOAT32_TO_INT32(block_size, value));              \
  }

inline void Float32ToInt32(const float *input, int32_t *output, int number) {
  int index = 0;

  MS_SIMD_RUN_X86_NO_SCALAR(SimdFloat32ToInt32CoreCalc, input, output, number, index);

  for (; index < number; ++index) {
    output[index] = (int32_t)input[index];
  }
}

inline void Float32ToInt64(const float *input, int64_t *output, int number) {
  int index = 0, index_512 = 0;

#if defined(ENABLE_AVX512)  // only support avx512
  for (int block_max_size = number - 8 + 1; index < block_max_size; index += 8, index_512 += 16) {
    MS_FLOAT32X16 val1 = MS_LD256_F32(input + index);              // read float32 x 8 = 256 data
    MS_ST256_EPI32(input + index_512, MS_FLOAT32_TO_INT64(val1));  // store int64 x 8 = 512 data
  }
#endif

  for (; index < number; ++index) {
    output[index] = (int64_t)input[index];
  }
}

inline void Int32ToInt64(const int32_t *input, int64_t *output, int number) {
  int index = 0, index_512 = 0;

#if defined(ENABLE_AVX512)  // only support avx512
  for (int block_max_size = number - 8 + 1; index < block_max_size; index += 8, index_512 += 16) {
    MS_INT32X16 val1 = MS_LD256_EPI32(input + index);            // read int32 x 8 = 256 data
    MS_ST256_EPI32(input + index_512, MS_INT32_TO_INT64(val1));  // store int64 x 8 = 512 data
  }
#endif

  for (; index < number; ++index) {
    output[index] = (int64_t)input[index];
  }
}

inline void Float32ToInt16(const float *input, int16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (int16_t)input[i];
  }
}

inline void BoolToInt32(const bool *input, int32_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (int32_t)input[i];
  }
}

inline void Float32ToBool(const float *input, bool *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (bool)input[i];
  }
}

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_NNACL_BASE_CAST_BASE_H_
