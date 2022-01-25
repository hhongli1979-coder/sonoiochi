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

#include <float.h>
#include "nnacl/fp16/reduce_fp16.h"
#include "nnacl/errorcode.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

int ReduceMeanFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                   int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (axis_size == 0) {
    return NNACL_ERR;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float tmp = 0.0;
      for (i = 0; i < axis_size; i++) {
        tmp += inner_src[i * inner_size];
      }
      *inner_dst = (float16_t)(tmp / axis_size);
    }
  }
  return NNACL_OK;
}

int ReduceMaxFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float tmp = -FLT_MAX;
      for (i = 0; i < axis_size; i++) {
        tmp = tmp > inner_src[i * inner_size] ? tmp : inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceMinFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float16_t tmp = 65504;  // fp16 max value
      for (i = 0; i < axis_size; i++) {
        tmp = tmp < inner_src[i * inner_size] ? tmp : inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceProdFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                   int tid, int thread_num) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  if (thread_num == 0) {
    return NNACL_PARAM_INVALID;
  }
  int i, j, k;
  for (j = tid; j < outer_size; j += thread_num) {
    const float16_t *outer_src = src_data + j * axis_size * inner_size;
    float16_t *outer_dst = dst_data + j * inner_size;
    for (k = 0; k < inner_size; k++) {
      const float16_t *inner_src = outer_src + k;
      float16_t *inner_dst = outer_dst + k;
      float16_t tmp = 1.0f;
      for (i = 0; i < axis_size; i++) {
        tmp *= inner_src[i * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceSumFp16(int outer_size, int inner_size, int axis_size, const float16_t *src_data, float16_t *dst_data,
                  int tid, int thread_num) {
  int stride = UP_DIV(outer_size, thread_num);
  int start = stride * tid;
  int end = MSMIN(outer_size, start + stride);
  int num = end - start;
#ifdef ENABLE_NEON
  int block_c8 = inner_size - inner_size % C8NUM;
#endif

  int src_stride = axis_size * inner_size;
  src_data += start * src_stride;
  dst_data += start * inner_size;

  for (int i = 0; i < num; i++, src_data += src_stride, dst_data += inner_size) {
    int j = 0;
#ifdef ENABLE_NEON
    for (; j < block_c8; j += C8NUM) {
      const float16_t *inner_src = src_data + j;
      float16_t *inner_dst = dst_data + j;
      float16x8_t tmp = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int k = 0; k < axis_size; k++) {
        tmp = vaddq_f16(tmp, vld1q_f16(inner_src + k * inner_size));
      }
      vst1q_f16(inner_dst, tmp);
    }
#endif
    for (; j < inner_size; j++) {
      const float16_t *inner_src = src_data + j;
      float16_t *inner_dst = dst_data + j;
      float tmp = 0.0f;
      for (int k = 0; k < axis_size; k++) {
        tmp += inner_src[k * inner_size];
      }
      *inner_dst = tmp;
    }
  }
  return NNACL_OK;
}

int ReduceMinCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                      int count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    const float16_t *inner_ptr = src_data + i;
    float16x8_t min0 = vld1q_f16(inner_ptr);
    float16x8_t min1 = vld1q_f16(inner_ptr + 8);
    float16x8_t min2 = vld1q_f16(inner_ptr + 16);
    float16x8_t min3 = vld1q_f16(inner_ptr + 24);
    float16x8_t min4 = vld1q_f16(inner_ptr + 32);
    float16x8_t min5 = vld1q_f16(inner_ptr + 40);
    float16x8_t min6 = vld1q_f16(inner_ptr + 48);
    float16x8_t min7 = vld1q_f16(inner_ptr + 56);

    for (int j = 1; j < axis_size; ++j) {
      const float16_t *in_ptr = inner_ptr + j * inner_size;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);
      float16x8_t in4 = vld1q_f16(in_ptr + 32);
      float16x8_t in5 = vld1q_f16(in_ptr + 40);
      float16x8_t in6 = vld1q_f16(in_ptr + 48);
      float16x8_t in7 = vld1q_f16(in_ptr + 56);

      min0 = vbslq_f16(vcltq_f16(min0, in0), min0, in0);
      min1 = vbslq_f16(vcltq_f16(min1, in1), min1, in1);
      min2 = vbslq_f16(vcltq_f16(min2, in2), min2, in2);
      min3 = vbslq_f16(vcltq_f16(min3, in3), min3, in3);
      min4 = vbslq_f16(vcltq_f16(min4, in4), min4, in4);
      min5 = vbslq_f16(vcltq_f16(min5, in5), min5, in5);
      min6 = vbslq_f16(vcltq_f16(min6, in6), min6, in6);
      min7 = vbslq_f16(vcltq_f16(min7, in7), min7, in7);
    }

    vst1q_f16(outer_dst, min0);
    vst1q_f16(outer_dst + 8, min1);
    vst1q_f16(outer_dst + 16, min2);
    vst1q_f16(outer_dst + 24, min3);
    vst1q_f16(outer_dst + 32, min4);
    vst1q_f16(outer_dst + 40, min5);
    vst1q_f16(outer_dst + 48, min6);
    vst1q_f16(outer_dst + 56, min7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float16_t *outer_dst = dst_data + i;
    const float16_t *inner_ptr = src_data + i;
    float16x8_t min0 = vld1q_f16(inner_ptr);
    float16x8_t min1 = vld1q_f16(inner_ptr + 8);
    float16x8_t min2 = vld1q_f16(inner_ptr + 16);
    float16x8_t min3 = vld1q_f16(inner_ptr + 24);

    for (int j = 1; j < axis_size; ++j) {
      const float16_t *in_ptr = inner_ptr + j * inner_size;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);

      min0 = vbslq_f16(vcltq_f16(min0, in0), min0, in0);
      min1 = vbslq_f16(vcltq_f16(min1, in1), min1, in1);
      min2 = vbslq_f16(vcltq_f16(min2, in2), min2, in2);
      min3 = vbslq_f16(vcltq_f16(min3, in3), min3, in3);
    }

    vst1q_f16(outer_dst, min0);
    vst1q_f16(outer_dst + 8, min1);
    vst1q_f16(outer_dst + 16, min2);
    vst1q_f16(outer_dst + 24, min3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t min = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      min = min > src_data[j * inner_size + i] ? src_data[j * inner_size + i] : min;
    }
    dst_data[i] = min;
  }

  return NNACL_OK;
}

int ReduceMaxCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                      int count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    const float16_t *inner_ptr = src_data + i;
    float16x8_t max0 = vld1q_f16(inner_ptr);
    float16x8_t max1 = vld1q_f16(inner_ptr + 8);
    float16x8_t max2 = vld1q_f16(inner_ptr + 16);
    float16x8_t max3 = vld1q_f16(inner_ptr + 24);
    float16x8_t max4 = vld1q_f16(inner_ptr + 32);
    float16x8_t max5 = vld1q_f16(inner_ptr + 40);
    float16x8_t max6 = vld1q_f16(inner_ptr + 48);
    float16x8_t max7 = vld1q_f16(inner_ptr + 56);

    for (int j = 1; j < axis_size; ++j) {
      const float16_t *in_ptr = inner_ptr + j * inner_size;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);
      float16x8_t in4 = vld1q_f16(in_ptr + 32);
      float16x8_t in5 = vld1q_f16(in_ptr + 40);
      float16x8_t in6 = vld1q_f16(in_ptr + 48);
      float16x8_t in7 = vld1q_f16(in_ptr + 56);

      max0 = vbslq_f16(vcgtq_f16(max0, in0), max0, in0);
      max1 = vbslq_f16(vcgtq_f16(max1, in1), max1, in1);
      max2 = vbslq_f16(vcgtq_f16(max2, in2), max2, in2);
      max3 = vbslq_f16(vcgtq_f16(max3, in3), max3, in3);
      max4 = vbslq_f16(vcgtq_f16(max4, in4), max4, in4);
      max5 = vbslq_f16(vcgtq_f16(max5, in5), max5, in5);
      max6 = vbslq_f16(vcgtq_f16(max6, in6), max6, in6);
      max7 = vbslq_f16(vcgtq_f16(max7, in7), max7, in7);
    }

    vst1q_f16(outer_dst, max0);
    vst1q_f16(outer_dst + 8, max1);
    vst1q_f16(outer_dst + 16, max2);
    vst1q_f16(outer_dst + 24, max3);
    vst1q_f16(outer_dst + 32, max4);
    vst1q_f16(outer_dst + 40, max5);
    vst1q_f16(outer_dst + 48, max6);
    vst1q_f16(outer_dst + 56, max7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float16_t *outer_dst = dst_data + i;
    const float16_t *inner_ptr = src_data + i;
    float16x8_t max0 = vld1q_f16(inner_ptr);
    float16x8_t max1 = vld1q_f16(inner_ptr + 8);
    float16x8_t max2 = vld1q_f16(inner_ptr + 16);
    float16x8_t max3 = vld1q_f16(inner_ptr + 24);

    for (int j = 1; j < axis_size; ++j) {
      const float16_t *in_ptr = inner_ptr + j * inner_size;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);

      max0 = vbslq_f16(vcgtq_f16(max0, in0), max0, in0);
      max1 = vbslq_f16(vcgtq_f16(max1, in1), max1, in1);
      max2 = vbslq_f16(vcgtq_f16(max2, in2), max2, in2);
      max3 = vbslq_f16(vcgtq_f16(max3, in3), max3, in3);
    }

    vst1q_f16(outer_dst, max0);
    vst1q_f16(outer_dst + 8, max1);
    vst1q_f16(outer_dst + 16, max2);
    vst1q_f16(outer_dst + 24, max3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t max = src_data[i];
    for (int j = 1; j < axis_size; ++j) {
      max = max < src_data[j * inner_size + i] ? src_data[j * inner_size + i] : max;
    }
    dst_data[i] = max;
  }

  return NNACL_OK;
}

int ReduceSumCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                      int count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(0.f);
    float16x8_t sum1 = vdupq_n_f16(0.f);
    float16x8_t sum2 = vdupq_n_f16(0.f);
    float16x8_t sum3 = vdupq_n_f16(0.f);
    float16x8_t sum4 = vdupq_n_f16(0.f);
    float16x8_t sum5 = vdupq_n_f16(0.f);
    float16x8_t sum6 = vdupq_n_f16(0.f);
    float16x8_t sum7 = vdupq_n_f16(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);
      float16x8_t in4 = vld1q_f16(in_ptr + 32);
      float16x8_t in5 = vld1q_f16(in_ptr + 40);
      float16x8_t in6 = vld1q_f16(in_ptr + 48);
      float16x8_t in7 = vld1q_f16(in_ptr + 56);

      sum0 = vaddq_f16(in0, sum0);
      sum1 = vaddq_f16(in1, sum1);
      sum2 = vaddq_f16(in2, sum2);
      sum3 = vaddq_f16(in3, sum3);
      sum4 = vaddq_f16(in4, sum4);
      sum5 = vaddq_f16(in5, sum5);
      sum6 = vaddq_f16(in6, sum6);
      sum7 = vaddq_f16(in7, sum7);
    }

    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
    vst1q_f16(outer_dst + 32, sum4);
    vst1q_f16(outer_dst + 40, sum5);
    vst1q_f16(outer_dst + 48, sum6);
    vst1q_f16(outer_dst + 56, sum7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(0.f);
    float16x8_t sum1 = vdupq_n_f16(0.f);
    float16x8_t sum2 = vdupq_n_f16(0.f);
    float16x8_t sum3 = vdupq_n_f16(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);

      sum0 = vaddq_f16(in0, sum0);
      sum1 = vaddq_f16(in1, sum1);
      sum2 = vaddq_f16(in2, sum2);
      sum3 = vaddq_f16(in3, sum3);
    }

    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceProdCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                       int count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(1.f);
    float16x8_t sum1 = vdupq_n_f16(1.f);
    float16x8_t sum2 = vdupq_n_f16(1.f);
    float16x8_t sum3 = vdupq_n_f16(1.f);
    float16x8_t sum4 = vdupq_n_f16(1.f);
    float16x8_t sum5 = vdupq_n_f16(1.f);
    float16x8_t sum6 = vdupq_n_f16(1.f);
    float16x8_t sum7 = vdupq_n_f16(1.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);
      float16x8_t in4 = vld1q_f16(in_ptr + 32);
      float16x8_t in5 = vld1q_f16(in_ptr + 40);
      float16x8_t in6 = vld1q_f16(in_ptr + 48);
      float16x8_t in7 = vld1q_f16(in_ptr + 56);

      sum0 = vmulq_f16(in0, sum0);
      sum1 = vmulq_f16(in1, sum1);
      sum2 = vmulq_f16(in2, sum2);
      sum3 = vmulq_f16(in3, sum3);
      sum4 = vmulq_f16(in4, sum4);
      sum5 = vmulq_f16(in5, sum5);
      sum6 = vmulq_f16(in6, sum6);
      sum7 = vmulq_f16(in7, sum7);
    }

    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
    vst1q_f16(outer_dst + 32, sum4);
    vst1q_f16(outer_dst + 40, sum5);
    vst1q_f16(outer_dst + 48, sum6);
    vst1q_f16(outer_dst + 56, sum7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(1.f);
    float16x8_t sum1 = vdupq_n_f16(1.f);
    float16x8_t sum2 = vdupq_n_f16(1.f);
    float16x8_t sum3 = vdupq_n_f16(1.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);

      sum0 = vmulq_f16(in0, sum0);
      sum1 = vmulq_f16(in1, sum1);
      sum2 = vmulq_f16(in2, sum2);
      sum3 = vmulq_f16(in3, sum3);
    }

    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t sum = 1.f;
    for (int j = 0; j < axis_size; ++j) {
      sum *= src_data[j * inner_size + i];
    }
    dst_data[i] = sum;
  }

  return NNACL_OK;
}

int ReduceMeanCalcFp16(const int inner_size, const int axis_size, const float16_t *src_data, float16_t *dst_data,
                       int count) {
  if (src_data == NULL || dst_data == NULL) {
    return NNACL_NULL_PTR;
  }
  int i = 0;
#ifdef ENABLE_NEON
  float16x8_t axis_dim = vdupq_n_f16(axis_size);
  int c64 = (count / C64NUM) * C64NUM;
  for (; i < c64; i += C64NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(0.f);
    float16x8_t sum1 = vdupq_n_f16(0.f);
    float16x8_t sum2 = vdupq_n_f16(0.f);
    float16x8_t sum3 = vdupq_n_f16(0.f);
    float16x8_t sum4 = vdupq_n_f16(0.f);
    float16x8_t sum5 = vdupq_n_f16(0.f);
    float16x8_t sum6 = vdupq_n_f16(0.f);
    float16x8_t sum7 = vdupq_n_f16(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);
      float16x8_t in4 = vld1q_f16(in_ptr + 32);
      float16x8_t in5 = vld1q_f16(in_ptr + 40);
      float16x8_t in6 = vld1q_f16(in_ptr + 48);
      float16x8_t in7 = vld1q_f16(in_ptr + 56);

      sum0 = vaddq_f16(in0, sum0);
      sum1 = vaddq_f16(in1, sum1);
      sum2 = vaddq_f16(in2, sum2);
      sum3 = vaddq_f16(in3, sum3);
      sum4 = vaddq_f16(in4, sum4);
      sum5 = vaddq_f16(in5, sum5);
      sum6 = vaddq_f16(in6, sum6);
      sum7 = vaddq_f16(in7, sum7);
    }

    sum0 = vdivq_f16(sum0, axis_dim);
    sum1 = vdivq_f16(sum1, axis_dim);
    sum2 = vdivq_f16(sum2, axis_dim);
    sum3 = vdivq_f16(sum3, axis_dim);
    sum4 = vdivq_f16(sum4, axis_dim);
    sum5 = vdivq_f16(sum5, axis_dim);
    sum6 = vdivq_f16(sum6, axis_dim);
    sum7 = vdivq_f16(sum7, axis_dim);
    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
    vst1q_f16(outer_dst + 32, sum4);
    vst1q_f16(outer_dst + 40, sum5);
    vst1q_f16(outer_dst + 48, sum6);
    vst1q_f16(outer_dst + 56, sum7);
  }

  int c32 = (count / C32NUM) * C32NUM;
  for (; i < c32; i += C32NUM) {
    float16_t *outer_dst = dst_data + i;
    float16x8_t sum0 = vdupq_n_f16(0.f);
    float16x8_t sum1 = vdupq_n_f16(0.f);
    float16x8_t sum2 = vdupq_n_f16(0.f);
    float16x8_t sum3 = vdupq_n_f16(0.f);

    for (int j = 0; j < axis_size; ++j) {
      const float16_t *in_ptr = src_data + j * inner_size + i;
      float16x8_t in0 = vld1q_f16(in_ptr);
      float16x8_t in1 = vld1q_f16(in_ptr + 8);
      float16x8_t in2 = vld1q_f16(in_ptr + 16);
      float16x8_t in3 = vld1q_f16(in_ptr + 24);

      sum0 = vaddq_f16(in0, sum0);
      sum1 = vaddq_f16(in1, sum1);
      sum2 = vaddq_f16(in2, sum2);
      sum3 = vaddq_f16(in3, sum3);
    }

    sum0 = vdivq_f16(sum0, axis_dim);
    sum1 = vdivq_f16(sum1, axis_dim);
    sum2 = vdivq_f16(sum2, axis_dim);
    sum3 = vdivq_f16(sum3, axis_dim);
    vst1q_f16(outer_dst, sum0);
    vst1q_f16(outer_dst + 8, sum1);
    vst1q_f16(outer_dst + 16, sum2);
    vst1q_f16(outer_dst + 24, sum3);
  }
#endif

  // remaining
  for (; i < count; ++i) {
    float16_t sum = 0.f;
    for (int j = 0; j < axis_size; ++j) {
      sum += src_data[j * inner_size + i];
    }
    dst_data[i] = (sum / axis_size);
  }

  return NNACL_OK;
}
